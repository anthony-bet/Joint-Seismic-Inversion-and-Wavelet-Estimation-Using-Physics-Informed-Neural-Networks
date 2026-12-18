"""Controlled auxiliary-branch comparison. Never trains on reference shifts.

Six short trials (three auxiliary sources, two seeds), fixed weights and fixed
Vp validation. Final regional inference/SEG-Y comes from seed 31 of the selected
source and is a pilot diagnostic, not a regional full-training experiment.
"""
import argparse
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import numpy as np
import torch
import yaml
from seismic_inversion.fourd.engine import train, infer, load_model
from seismic_inversion.fourd.data import PairedData
from seismic_inversion.fourd.synthetic import make_example
from seismic_inversion.fourd.registration import predict, registered_forward, local_correlation_error


def save(path, value):
    temporary = Path(path).with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)


@torch.no_grad()
def diagnostic(checkpoint):
    model,saved = load_model(checkpoint,'cuda')
    data = PairedData(saved['config'],normalization=saved['normalization'])
    # Fixed training traces only; this metric does not enter model selection.
    ids = saved['train_indices'][::max(1,len(saved['train_indices'])//64)][:64]
    items = [data.item(int(i)) for i in ids]
    batch = {key:torch.stack([item[key] for item in items]).cuda() for key in items[0]}
    out = predict(model,batch)
    state = registered_forward(out,batch,model.dt_ms,model.max_shift_ms)
    mask = state['valid'].all(dim=1,keepdim=True)
    scale = data.normalization['seismic_std']
    before = local_correlation_error(batch['seismic'][:,1:]/scale,batch['seismic'][:,:1]/scale,mask)
    after = local_correlation_error(state['aligned_monitor']/scale,batch['seismic'][:,:1]/scale,mask)
    roi = batch['seismic_mask'].all(dim=1,keepdim=True)
    shift = out['time_shift_ms'][roi].double()
    result = dict(population='64 fixed training seismic traces; diagnostic only',
        local_ncc_error_before=float(before),local_ncc_error_after=float(after),
        shift_min_ms=float(shift.min()),shift_max_ms=float(shift.max()),
        shift_rms_ms=float(shift.square().mean().sqrt()),
        cap_fraction=float((shift.abs() >= .95*model.max_shift_ms).float().mean()))
    del model,data,batch,items,out,state
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/unisim_train_4d_registered.yaml')
    parser.add_argument('--output',required=True)
    parser.add_argument('--smoke-only',action='store_true')
    args = parser.parse_args()
    root = Path(args.output).resolve(); root.mkdir(parents=True,exist_ok=False)
    source = Path(__file__).resolve().parents[1]/'src/seismic_inversion/fourd'
    shutil.copytree(source,root/'source_snapshot',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(__file__,root/Path(__file__).name)
    started = time.monotonic()
    def status(stage,**fields):
        save(root/'status.json',dict(stage=stage,pid=os.getpid(),elapsed_s=time.monotonic()-started,
            updated_at=datetime.now().astimezone().isoformat(),**fields))
        print(stage,fields,flush=True)
    try:
        if args.smoke_only:
            status('smoke_cuda')
            config = make_example(root/'fixture',native=True)
            config['training'].update(criterion='mse',evaluate_test_after_training=False,
                loss_balancing=dict(method='relobralo',warmup_steps=0,update_every=1))
            config['wandb'] = dict(enabled=True,mode='offline',project='native-4d-smoke',
                section_max_traces=8,image_every_epochs=1)
            checkpoint = train(config,root/'training','cuda')
            infer(checkpoint,root/'prediction','cuda',plots=True)
            status('complete',checkpoint=str(checkpoint),test_labels_used_for_selection=False)
            return 0
        base = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
        base['data']['pair'] = str(Path(base['data']['pair']).resolve())
        records, frozen_population = [], {}
        for seed in (31,73):
            for auxiliary in ('off','observed','synthetic'):
                name = f'{auxiliary}_seed{seed}'
                config = copy.deepcopy(base)
                config['registration']['auxiliary_source'] = auxiliary
                config['training'].update(seed=seed,epochs=24,max_minutes=2.,seismic_trace_limit=1024,
                    evaluate_test_after_training=False,loss_balancing=dict(method='fixed'),log_every_steps=0)
                if auxiliary == 'off':
                    config['training']['weights'][8] = 0.
                config['wandb'].update(enabled=True,mode='online',image_every_epochs=0,
                    name=root.name+'_'+name,group=root.name)
                status('pilots',current=name,completed=len(records),total=6)
                checkpoint = train(config,root/name,'cuda')
                saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
                last = torch.load(checkpoint.parent/'last.ckpt',map_location='cpu',weights_only=False)
                if last['step'] != 768:
                    raise RuntimeError(f'{name} completed {last["step"]}, not 768 updates; abort unequal comparison')
                population = dict(train=saved['train_indices'],reference=saved['reference_indices'],normalization=saved['normalization'])
                if seed in frozen_population and population != frozen_population[seed]:
                    raise RuntimeError('Pilot data/reference population changed within a seed')
                frozen_population[seed] = population
                records.append(dict(source=auxiliary,seed=seed,updates=last['step'],best_epoch=saved['epoch'],
                    validation=saved['validation'],checkpoint=str(checkpoint),diagnostic=diagnostic(checkpoint)))
                save(root/'pilot_results.json',records)
                del saved,last
                import wandb
                wandb.teardown()
        summary = {}
        for auxiliary in ('off','observed','synthetic'):
            scores = [r['validation']['selection_loss'] for r in records if r['source']==auxiliary]
            summary[auxiliary] = dict(mean_validation=float(np.mean(scores)),std_validation=float(np.std(scores,ddof=1)),scores=scores)
        selected = min(summary,key=lambda source:summary[source]['mean_validation'])
        selection = dict(selected=selected,methods=summary,criterion='fixed L1_val+L2_val+L8_val, training scales',
            seeds=[31,73],updates_per_pilot=768,reference_shift_used=False,test_labels_used_for_selection=False,
            frozen_at=datetime.now().astimezone().isoformat(),scope='short auxiliary-source pilots, not full regional training')
        save(root/'selection.json',selection)
        checkpoint = Path(next(r['checkpoint'] for r in records if r['source']==selected and r['seed']==31))
        shutil.copy2(checkpoint.parent/'config.yaml',root/'selected_pilot_config.yaml')
        status('inference_selected_pilot',source=selected,checkpoint=str(checkpoint))
        infer(checkpoint,root/'prediction','cuda',plots=True)
        manifest = json.loads((root/'prediction/segy/manifest.json').read_text(encoding='utf-8'))
        if not manifest.get('complete') or len(manifest['products']) != 14:
            raise RuntimeError('Native SEG-Y export did not verify all 14 products')
        status('complete',source=selected,checkpoint=str(checkpoint),products=14)
        return 0
    except Exception as exc:
        status('failed',error=f'{type(exc).__name__}: {exc}')
        (root/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise


if __name__ == '__main__':
    raise SystemExit(main())
