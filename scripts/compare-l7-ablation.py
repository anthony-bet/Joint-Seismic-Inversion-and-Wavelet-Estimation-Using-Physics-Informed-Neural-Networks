"""Compare completed validation-selected runs; never consult reference/test during training."""
import argparse
import csv
import ctypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback
import numpy as np
import yaml


def shared_bytes(path):
    """Do not prevent the Windows trainer's atomic status/checkpoint renames."""
    if os.name!='nt':return Path(path).read_bytes()
    import msvcrt
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateFileW.argtypes=[ctypes.c_wchar_p,ctypes.c_uint32,ctypes.c_uint32,ctypes.c_void_p,ctypes.c_uint32,ctypes.c_uint32,ctypes.c_void_p]
    kernel.CreateFileW.restype=ctypes.c_void_p
    handle=kernel.CreateFileW(str(Path(path).resolve()),0x80000000,7,None,3,128,None)
    if handle==ctypes.c_void_p(-1).value:raise OSError(ctypes.get_last_error(),'Cannot read shared file')
    descriptor=msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY)
    with os.fdopen(descriptor,'rb') as stream:return stream.read()


def read_json(path):return json.loads(shared_bytes(path).decode('utf-8-sig'))


def save_json(path,value):
    path=Path(path); temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(temporary,path)


def array(path,name):return np.load(Path(path)/f'{name}.npy',mmap_mode='r',allow_pickle=False)


def config_changes(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        result=[]
        for key in sorted(set(a)|set(b)):
            if key not in a or key not in b:result.append(f'{prefix}.{key}'.lstrip('.'))
            else:result.extend(config_changes(a[key],b[key],f'{prefix}.{key}'.lstrip('.')))
        return result
    if isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
        return [item for i,(x,y) in enumerate(zip(a,b)) for item in config_changes(x,y,f'{prefix}[{i}]')]
    return [] if a==b else [prefix]


def metric_change(name,baseline,ablation,unit='',higher_is_better=False):
    if baseline is None or ablation is None:
        return dict(metric=name,baseline=baseline,without_l7=ablation,unit=unit,delta=None,improvement_percent=None)
    delta=float(ablation)-float(baseline)
    # Percent improvement is only meaningful for positive, lower-is-better errors.
    improvement=100*(baseline-ablation)/baseline if baseline>0 and not higher_is_better else None
    return dict(metric=name,baseline=float(baseline),without_l7=float(ablation),unit=unit,
                delta=delta,improvement_percent=improvement,
                better='without_l7' if (delta>0 if higher_is_better else delta<0) else 'with_l7' if delta else 'tie')


def scores(estimated,reference,mask):
    mask=mask & np.isfinite(estimated) & np.isfinite(reference)
    p,r=np.asarray(estimated)[mask].astype(float),np.asarray(reference)[mask].astype(float)
    if not len(p):raise ValueError('No comparable reference samples')
    error=p-r; variance=np.sum((r-r.mean())**2)
    return dict(samples=len(p),mae_ms=float(abs(error).mean()),rmse_ms=float(np.sqrt(np.mean(error**2))),
        bias_ms=float(error.mean()),r2=float(1-np.sum(error**2)/variance) if variance>0 else None,
        pcc=float(np.corrcoef(p,r)[0,1]) if p.std()>0 and r.std()>0 else None,
        rms_amplitude_ratio=float(np.linalg.norm(p)/np.linalg.norm(r)) if np.any(r) else None)


def read_reference(path,xy,t,xy_bytes,tolerance):
    import segyio
    from scipy.spatial import cKDTree
    with segyio.open(str(path),ignore_geometry=True) as stream:
        scalar=stream.attributes(segyio.TraceField.SourceGroupScalar)[:].astype(float)
        factor=np.where(scalar<0,1/np.maximum(abs(scalar),1),np.where(scalar==0,1,scalar))
        source_xy=np.column_stack([stream.attributes(byte)[:]*factor for byte in xy_bytes])
        distance,ids=cKDTree(source_xy).query(xy)
        if distance.max()>tolerance or len(np.unique(ids))!=len(ids):
            raise ValueError('Reference XY do not match uniquely')
        indices=np.searchsorted(stream.samples,t)
        if (indices>=len(stream.samples)).any() or not np.allclose(stream.samples[indices],t,rtol=0,atol=1e-6):
            raise ValueError('Reference absolute TWT grid differs')
        values=np.stack([stream.trace.raw[int(i)][indices] for i in ids])
        if not np.isfinite(values).all():raise ValueError('Nonfinite reference shifts')
        info=dict(path=str(Path(path).resolve()),size_bytes=Path(path).stat().st_size,
            reference_traces=stream.tracecount,max_xy_distance=float(distance.max()),
            amplitude_scale_to_ms=1.,quantity_assumption='cumulative event shift, sign as stored',
            ground_truth_status='supplied reference; header does not establish exact synthetic truth or amplitude units',
            usage='post-selection only; never training or model selection')
        header=bytes(stream.text[0]).decode('ascii',errors='replace')
    return values,info,header


def run_info(root):
    if read_json(root/'status.json')['stage']!='complete':raise ValueError('Require completed train/inference runs')
    config=yaml.safe_load((root/'requested_config.yaml').read_text(encoding='utf-8'))
    manifest=read_json(root/'training/manifest.json')
    with (root/'training/metrics.csv').open(encoding='utf-8',newline='') as handle:
        rows=[{key:float(value) for key,value in row.items()} for row in csv.DictReader(handle)]
    test=read_json(root/'training/test_metrics.json')
    best=int(test['best_epoch']); selected=next(row for row in rows if int(row['epoch'])==best)
    assert selected['validation_loss']==min(row['validation_loss'] for row in rows)
    segy=read_json(root/'prediction/segy/manifest.json')
    assert segy['complete'] and len(segy['products'])==15 and all(item['verified'] for item in segy['products'].values())
    return dict(root=root,config=config,manifest=manifest,rows=rows,best=best,selected=selected,
        test=test['test'],regional=read_json(root/'prediction/metrics.json'),
        metadata=read_json(root/'prediction/metadata.json'),wandb=read_json(root/'training/wandb_run.json'),
        weights=read_json(root/'training/selected_weights.json'),status=read_json(root/'status.json'))


def compare(baseline,ablation,output,reference=None,preflight=None,section_y=7517385.):
    # This is deliberately the first place any ablation test metric is read.
    b,a=run_info(baseline),run_info(ablation)
    changes=config_changes(b['config'],a['config'])
    if changes!=['training.weights[6]']:raise ValueError(f'Unexpected configuration differences: {changes}')
    assert b['config']['training']['weights'][6]==1 and a['config']['training']['weights'][6]==0
    for key in ('normalization','train_indices','reference_indices','splits','boundary','torch','numpy','python','gpu'):
        assert b['manifest'][key]==a['manifest'][key],f'Mismatch: {key}'
    for source in (baseline/'source_snapshot/fourd').glob('*.py'):
        assert source.read_bytes()==(ablation/'source_snapshot/fourd'/source.name).read_bytes(),source.name
    for row in a['rows']:
        assert row['lambda_L7']==row['weighted_L7']==0
    pair=Path(a['config']['data']['pair'])
    if preflight:
        for name,digest in read_json(preflight)['data_sha256'].items():
            assert hashlib.sha256((pair/name).read_bytes()).hexdigest()==digest,f'Dataset changed: {name}'
    bp,ap=baseline/'prediction',ablation/'prediction'
    xy,t,roi=array(pair,'xy'),array(pair,'time_ms'),array(pair,'seismic_mask')[:,0].astype(bool)
    for directory in (bp,ap):
        assert np.array_equal(array(directory,'xy'),xy) and np.array_equal(array(directory,'time_ms'),t)
    for name in ('seismic_valid_mask','seismic_roi_valid_mask','time_shift_valid_mask','aligned_seismic_valid_mask'):
        assert np.array_equal(array(bp,name),array(ap,name)),f'Population differs: {name}'
    rows=[metric_change('validation.selection_loss',b['selected']['validation_loss'],a['selected']['validation_loss'])]
    for prop in ('vp_base','vp_monitor','delta_vp'):
        assert b['test'][prop]['samples']==a['test'][prop]['samples']
        for key in ('mae_m_s','rmse_m_s','r2_samplewise','pcc_trace_mean'):
            rows.append(metric_change(f'test.{prop}.{key}',b['test'][prop][key],a['test'][prop][key],
                'm/s' if key.endswith('m_s') else '',key in ('r2_samplewise','pcc_trace_mean')))
    rows.append(metric_change('test.fixed_selection_loss',b['test']['selection_loss'],a['test']['selection_loss']))
    for scope in ('reconstruction','reconstruction_roi'):
        for survey in ('baseline','monitor','difference'):
            bm,am=b['regional'][scope][survey],a['regional'][scope][survey]
            assert bm['samples']==am['samples']
            for key in ('mae','rmse'):
                rows.append(metric_change(f'{scope}.{survey}.{key}',bm[key],am[key],'seismic amplitude'))
    for key in ('mae','rmse'):
        rows.append(metric_change(f'physical_residual.{key}',b['regional']['physical_residual'][key],a['regional']['physical_residual'][key]))

    # All figures use fixed baseline-geometry indices and shared color scales.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from seismic_inversion.fourd.tracking import section_indices
    ids,y=section_indices(xy,256,section_y); x=xy[ids,0]
    images={}
    def panel(ax,values,title,limits,cmap='RdBu_r',mask=None):
        values=np.where(mask,values,np.nan) if mask is not None else values
        mesh=ax.pcolormesh(x,t,values.T,shading='nearest',cmap=cmap,vmin=limits[0],vmax=limits[1],rasterized=True)
        ax.set(title=title,xlabel='X (m)',ylabel='TWT (ms)',ylim=(t[-1],t[0]))
        return mesh
    def save(fig,name):
        path=output/f'{name}.png';fig.savefig(path,dpi=140);plt.close(fig);images[name]=str(path)
    def symmetric(values):
        high=max(float(np.percentile(abs(np.concatenate([np.asarray(value).ravel() for value in values])),99)),1e-8)
        return -high,high

    fig,axes=plt.subplots(2,2,figsize=(12,9),constrained_layout=True)
    for ax,key,title in zip(axes.ravel(),('validation_loss','L7','L8','L6'),
            ('Validação fixa; estrela = checkpoint selecionado','L7 bruta (diagnóstico também sem L7)','L8: ΔVp nos poços de treino','L6: consistência física')):
        for run,label in ((b,'Com L7'),(a,'Sem L7')):
            ax.plot([r['steps'] for r in run['rows']],[r[key] for r in run['rows']],label=label)
            if key=='validation_loss':ax.scatter(run['selected']['steps'],run['selected'][key],marker='*',s=120)
        ax.set(title=title,xlabel='Atualizações do otimizador',ylabel=key);ax.legend();ax.grid(alpha=.2)
    save(fig,'training_comparison')

    fig,axes=plt.subplots(4,2,figsize=(14,17),sharex=True,sharey=True,constrained_layout=True)
    for i,(name,title) in enumerate((('vp_base','Vp base'),('vp_monitor','Vp produtor'),('delta_vp','ΔVp'),('time_shift_ms','Time shift S (ms)'))):
        fields=[array(directory,name)[ids,0] for directory in (bp,ap)]
        limits=(min(float(v.min()) for v in fields),max(float(v.max()) for v in fields)) if i<2 else symmetric(fields)
        for j,(values,label,run) in enumerate(zip(fields,('Com L7','Sem L7'),(b,a))):
            mesh=panel(axes[i,j],values,f'{title}; {label}; época {run["best"]}',limits,'viridis' if i<2 else 'RdBu_r')
        fig.colorbar(mesh,ax=list(axes[i]),label='ms' if i==3 else 'm/s')
    fig.suptitle(f'Checkpoints selecionados pela validação; Y={y:g}; janela completa do viewer')
    save(fig,'inversion_comparison')

    fig,axes=plt.subplots(3,3,figsize=(16,12),sharex=True,sharey=True,constrained_layout=True)
    for i,survey in enumerate(('baseline','monitor','difference')):
        if i<2:
            observed=array(pair,f'seismic_{survey}')[ids,0]
            estimated=[array(directory,f'seismic_{"base" if i==0 else "monitor"}_estimated')[ids,0] for directory in (bp,ap)]
        else:
            observed=array(pair,'seismic_monitor')[ids,0]-array(pair,'seismic_baseline')[ids,0]
            estimated=[array(directory,'seismic_monitor_estimated')[ids,0]-array(directory,'seismic_base_estimated')[ids,0] for directory in (bp,ap)]
        fields=[observed,*estimated];limits=symmetric(fields)
        for j,(field,label) in enumerate(zip(fields,('Observada','Com L7','Sem L7'))):
            mesh=panel(axes[i,j],field,f'{survey}: {label}',limits)
        fig.colorbar(mesh,ax=list(axes[i]),label='Amplitude')
    fig.suptitle(f'Sísmicas em seus tempos de aquisição; Y={y:g}; mesma escala por linha')
    save(fig,'seismic_comparison')

    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for directory,label in ((bp,'Com L7'),(ap,'Sem L7')):
        w=np.asarray(array(directory,'wavelet')).ravel()
        axes[0].plot(array(directory,'wavelet_time_ms'),w,label=label)
        axes[1].plot(array(directory,'frequency_hz'),np.asarray(array(directory,'amplitude_spectrum')).ravel(),label=label)
    axes[0].set(xlabel='Lag (ms)',ylabel='Amplitude',title='Wavelet estimada; sem referência de verdade')
    axes[1].set(xlabel='Frequência (Hz)',ylabel='Amplitude espectral',title='Espectro estimado')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    save(fig,'wavelet_comparison')

    reference_report=None
    if reference:
        # Only reached after BOTH selected-checkpoint evaluations are complete.
        geometry=read_json(pair/'pair.json')
        ref,info,header=read_reference(reference,xy,t,geometry['xy_header_bytes'],a['config']['data']['xy_tolerance'])
        (output/'reference_text_header.txt').write_text(header,encoding='utf-8')
        relative=ref.astype(float)-ref[:,:1].astype(float)
        ref_interval=np.diff(ref.astype(float),axis=1)
        interval_mask=roi[:,:-1]&roi[:,1:]
        reference_report=dict(metadata=info,datum=dict(location='first original exported sample',twt_ms=float(t[0]),
            removed_reference_offset_min_ms=float(ref[:,0].min()),removed_reference_offset_max_ms=float(ref[:,0].max())),scores={})
        for run,directory,label in ((b,bp,'with_l7'),(a,ap,'without_l7')):
            estimated=array(directory,'time_shift_ms')[:,0]
            reference_report['scores'][label]=dict(cumulative_as_stored=scores(estimated,ref,roi),
                cumulative_first_sample_zero=scores(estimated,relative,roi),
                interval=scores(array(directory,'time_shift_interval_ms')[:,0,:-1],ref_interval,interval_mask))
        for scope in ('cumulative_as_stored','cumulative_first_sample_zero','interval'):
            for key in ('mae_ms','rmse_ms','r2','pcc'):
                rows.append(metric_change(f'shift_reference.{scope}.{key}',reference_report['scores']['with_l7'][scope][key],
                    reference_report['scores']['without_l7'][scope][key],'ms' if key.endswith('_ms') else '',key in ('r2','pcc')))
        fig,axes=plt.subplots(2,3,figsize=(16,9),sharex=True,sharey=True,constrained_layout=True)
        shift_fields=[relative[ids],array(bp,'time_shift_ms')[ids,0],array(ap,'time_shift_ms')[ids,0]]
        interval_fields=[np.pad(ref_interval[ids],((0,0),(0,1)),constant_values=np.nan),
            array(bp,'time_shift_interval_ms')[ids,0],array(ap,'time_shift_interval_ms')[ids,0]]
        for i,(fields,title) in enumerate(((shift_fields,'S acumulado'),(interval_fields,'δt intervalar'))):
            finite=[np.asarray(v)[np.isfinite(v)&roi[ids]] for v in fields]
            limits=symmetric(finite)
            for j,(field,label) in enumerate(zip(fields,('Referência fornecida','Com L7','Sem L7'))):
                mesh=panel(axes[i,j],field,f'{title}: {label}',limits,mask=roi[ids])
            fig.colorbar(mesh,ax=list(axes[i]),label='ms')
        fig.suptitle(f'Diagnóstico posterior à seleção; Y={y:g}; S referência relativo a {t[0]:g} ms; somente ROI')
        save(fig,'shift_reference_comparison')

    fig,ax=plt.subplots(figsize=(11,4),constrained_layout=True)
    positions=np.arange(9)
    for offset,run,label in ((-.18,b,'Com L7'),(.18,a,'Sem L7')):
        ax.bar(positions+offset,run['weights']['last_used_weights'],width=.36,label=label)
    ax.set(xticks=positions,xticklabels=[f'L{i+1}' for i in positions],ylabel='Peso efetivo no checkpoint selecionado',
        title='ReLoBRaLo: outros pesos também se adaptam ao retirar L7');ax.legend()
    save(fig,'selected_weights_comparison')
    def summary(run):
        return dict(path=str(run['root']),wandb=run['wandb'],selected_epoch=run['best'],
            selected_step=int(run['selected']['steps']),validation_loss=run['selected']['validation_loss'],
            total_updates=int(run['rows'][-1]['steps']),last_epoch=int(run['rows'][-1]['epoch']),
            training_elapsed_s=run['rows'][-1]['elapsed_s'],completed_at=run['status']['completed_at'],
            test=run['test'],regional=run['regional'],selected_weights=run['weights']['last_used_weights'])
    report=dict(compared_at=datetime.now().astimezone().isoformat(),baseline=summary(b),without_l7=summary(a),
        checks=dict(config_differences=changes,source_identical=True,normalization_and_splits_identical=True,
            regional_masks_and_sample_counts_identical=True,no_l7_weight_zero_all_epochs=True,
            reference_only_after_both_runs_complete=True),metrics=rows,shift_reference=reference_report,images=images,
        limitations=['Single seed; CUDA scatter accumulation can be nondeterministic; no statistical significance claim.',
            'Equal wall-clock budget; numbers of optimizer updates may differ.',
            'ReLoBRaLo is retained: dropping L7 changes the other adaptive weights and coefficient budget (7.11 -> 6.11).',
            'Test wells have been inspected in earlier experiments; this comparison is exploratory, not a fresh confirmatory holdout.',
            'Seismic differences include native-time registration and amplitude changes; reconstruction alone is not inversion accuracy.',
            'Reference shift is a supplied diagnostic, not certified exact ground truth; no reference wavelet is available.'])
    save_json(output/'comparison.json',report)
    with (output/'metrics.csv').open('x',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:writer.writerow({key:row.get(key) for key in rows[0]})
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','ablation','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--reference');parser.add_argument('--preflight');parser.add_argument('--wait',action='store_true')
    parser.add_argument('--upload',action='store_true')
    args=parser.parse_args()
    baseline,ablation,output=map(lambda value:Path(value).resolve(),(args.baseline,args.ablation,args.output))
    workspace=Path(__file__).resolve().parents[1]
    if any(not path.is_relative_to(workspace) for path in (baseline,ablation,output)):raise ValueError('Paths must stay inside workspace')
    output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,output/Path(__file__).name)
    def status(stage,**values):
        save_json(output/'status.json',dict(stage=stage,pid=os.getpid(),updated_at=datetime.now().astimezone().isoformat(),**values))
        print(stage,values,flush=True)
    try:
        started=time.monotonic();status('waiting_training')
        while True:
            state=read_json(ablation/'status.json')['stage']
            if state=='complete':break
            if state in ('failed','stopped','cancelled') or not args.wait:raise RuntimeError(f'Ablation is {state}')
            if time.monotonic()-started>10800:raise TimeoutError('Three-hour wait exceeded')
            time.sleep(10)
        status('comparing')
        report=compare(baseline,ablation,output,Path(args.reference) if args.reference else None,
            Path(args.preflight) if args.preflight else None)
        if args.upload:
            import wandb
            info=report['without_l7']['wandb'];status('uploading',run_id=info['id'])
            with wandb.init(entity=info['entity'],project=info['project'],id=info['id'],resume='must',mode='online',
                dir=str(output),save_code=False,settings=wandb.Settings(disable_git=True,disable_code=True)) as run:
                payload={'ablation_l7/baseline_url':report['baseline']['wandb']['url']}
                for row in report['metrics']:
                    for name,key in (('with_l7','baseline'),('without_l7','without_l7'),('delta','delta')):
                        if row.get(key) is not None:payload[f'ablation_l7/{name}/{row["metric"]}']=row[key]
                payload.update({f'ablation_l7/images/{name}':wandb.Image(path) for name,path in report['images'].items()})
                run.log(payload);run.summary.update({'ablation_l7/comparison_complete':True,
                    'ablation_l7/baseline_url':report['baseline']['wandb']['url'],'ablation_l7/single_seed':True})
        status('complete',comparison=str(output/'comparison.json'),uploaded=bool(args.upload))
        return 0
    except Exception as exc:
        status('failed',error=f'{type(exc).__name__}: {exc}')
        (output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise


if __name__=='__main__':raise SystemExit(main())
