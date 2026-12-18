"""Fixed-budget objective ablation. Select on Vp validation, then inspect shift reference.

The shift reference is opened only after selected.json is written. It never enters
normalization, optimization or checkpoint selection. This is a development pilot,
not an independent held-out accuracy study (the reference was inspected previously).
"""
import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import random
import shutil
import numpy as np
import torch
import yaml
from seismic_inversion.fourd.data import PairedData
from seismic_inversion.fourd.engine import train, load_model, evaluate
from seismic_inversion.fourd.tracking import Tracker
import segyio


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def segment_cumulative(interval, reference, roi):
    estimated, target = np.full_like(interval, np.nan), np.full_like(reference, np.nan)
    for i, mask in enumerate(roi):
        edges = np.diff(np.r_[False, mask, False].astype(int))
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            estimated[i, start:stop] = np.r_[0., np.cumsum(interval[i, start:stop-1])]
            target[i, start:stop] = reference[i, start:stop]-reference[i, start]
    return estimated, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-training', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reference', required=True, help='POST-SELECTION DIAGNOSTICS ONLY')
    args = parser.parse_args()
    root = Path(args.output); root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, root/Path(__file__).name)
    shutil.copytree(Path(__file__).resolve().parents[1]/'src/seismic_inversion/fourd', root/'source_snapshot',
                    ignore=shutil.ignore_patterns('__pycache__'))
    previous = Path(args.previous_training)
    original = yaml.safe_load((previous/'config.yaml').read_text(encoding='utf-8'))
    torch.set_num_threads(1)
    candidates = {}
    for name, ratio_weight in (('control_l7', None), ('paired_l8', 1.)):
        config = copy.deepcopy(original)
        config['training'].update(epochs=24, max_minutes=1.5, seismic_trace_limit=1024,
            evaluate_test_after_training=False, validation_log_ratio_weight=1., log_every_steps=0,
            log_ratio_scale_floor=.005)
        if ratio_weight is not None:
            config['training']['weights'].append(ratio_weight)
        config['export'] = {'segy': False}
        config['wandb'].update(enabled=True, mode='offline', image_every_epochs=0)
        print(f'Starting {name}: 24 epochs, <=90s training, fixed 1024 training seismic traces', flush=True)
        (root/f'{name}.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        checkpoint = train(config, root/name, 'cuda')
        model, saved = load_model(checkpoint, 'cuda')
        candidates[name] = dict(checkpoint=str(checkpoint.resolve()), epoch=saved['epoch'], validation=saved['validation'])
        del model
        # W&B offline logs remain local; release Windows file handles between runs.
        import wandb
        wandb.teardown()
    # Compare historical checkpoints with exactly the same TRAIN-fitted q scale.
    data = PairedData(original)
    for name, filename in (('previous_best', 'best.ckpt'), ('previous_last', 'last.ckpt')):
        model, saved = load_model(previous/filename, 'cuda')
        val = evaluate(model, data.dataset('val'), data.normalization, 4, 'cuda', 'mae', original['training']['weights'], 1.)
        candidates[name] = dict(checkpoint=str((previous/filename).resolve()), epoch=saved['epoch'], validation=val)
        del model
    selected = min(candidates, key=lambda key: candidates[key]['validation']['selection_loss'])
    frozen = dict(selected=selected, candidates=candidates,
        criterion='L1_val + L2_val + scaled paired log-Vp ratio MAE; all scales from training only',
        qscale=data.normalization['log_vp_ratio_scale'], reference_shift_used=False,
        test_labels_used_for_selection=False, frozen_at=datetime.now().astimezone().isoformat())
    write(root/'selected.json', frozen)
    print('SELECTION FROZEN: '+selected, flush=True)
    # Only now load the shift reference. No retraining or re-selection follows.
    section_y = 7517385.
    xy = data.surveys[0].xy
    ids = np.flatnonzero(np.isclose(xy[:, 1], section_y, atol=1e-4, rtol=0))
    ids = ids[np.argsort(xy[ids, 0])]
    roi = np.stack([data.raw(int(i))[1].all(axis=0) for i in ids])
    time = data.surveys[0].time
    with segyio.open(args.reference, ignore_geometry=True) as handle:
        scalar = handle.attributes(segyio.TraceField.SourceGroupScalar)[:].astype(float)
        factor = np.where(scalar < 0, 1/np.maximum(abs(scalar),1), np.where(scalar == 0, 1, scalar))
        reference_xy = np.column_stack([handle.attributes(byte)[:]*factor for byte in (73,77)])
        source = data.surveys[0].source[ids]
        np.testing.assert_allclose(reference_xy[source], xy[ids], atol=1e-4, rtol=0)
        samples = np.searchsorted(handle.samples, time)
        np.testing.assert_allclose(handle.samples[samples], time, atol=1e-6, rtol=0)
        reference = np.stack([handle.trace.raw[int(i)][samples] for i in source]).astype(float)
    reference_interval = np.diff(reference, axis=1)
    interval_mask = roi[:, :-1] & roi[:, 1:]
    results, maps = {}, {}
    for name in dict.fromkeys(('previous_best', selected)):
        model, saved = load_model(candidates[name]['checkpoint'], 'cuda')
        shifts = []
        with torch.no_grad():
            wavelet = model.estimate_wavelet()
            for start in range(0, len(ids), 32):
                x = torch.stack([data.item(int(i))['input'] for i in ids[start:start+32]]).cuda()
                shifts.append(model(x, wavelet)['time_shift_interval_ms'][:, 0].cpu().numpy())
        shifts = np.concatenate(shifts).astype(float)
        accumulated, target = segment_cumulative(shifts, reference, roi)
        valid = roi & np.isfinite(accumulated)
        results[name] = dict(epoch=saved['epoch'], interval_rmse_ms=float(np.mean((shifts[:,:-1]-reference_interval)[interval_mask]**2)**.5),
            cumulative_roi_top_rmse_ms=float(np.mean((accumulated-target)[valid]**2)**.5),
            cumulative_roi_top_mae_ms=float(abs(accumulated-target)[valid].mean()),
            cumulative_pcc=float(np.corrcoef(accumulated[valid], target[valid])[0,1]),
            interval_range_ms=[float(shifts[roi].min()), float(shifts[roi].max())])
        maps[name] = accumulated
    write(root/'post_selection_shift_diagnostic.json', dict(section_y=section_y, section_traces=len(ids),
        reference_convention='assumed cumulative ms, datum reset at each ROI segment top',
        development_reference_previously_inspected=True, results=results))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,2,figsize=(14,9),sharex=True,sharey=True,constrained_layout=True)
    fields = [target, maps['previous_best'], maps[selected], maps[selected]-target]
    titles = ['Referência: acumulado relativo ao topo da ROI', 'Anterior: época 1',
              f'Selecionado pela validação: {selected}', 'Resíduo selecionado − referência']
    limit = max(float(np.nanmax(abs(a[roi]))) for a in fields)
    for ax, values, title in zip(axes.ravel(), fields, titles):
        im = ax.imshow(np.where(roi, values, np.nan).T, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit,
                       extent=[xy[ids,0].min(), xy[ids,0].max(), time[-1], time[0]])
        ax.set(title=title, xlabel='X (m)', ylabel='TWT (ms)'); fig.colorbar(im, ax=ax, label='Shift (ms)')
    fig.suptitle(f'Y={section_y:.0f} m; referência acessada após congelar a seleção')
    fig.savefig(root/'shift_comparison.png',dpi=150); plt.close(fig)
    print(json.dumps(dict(selection=frozen, posterior=results),indent=2,allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
