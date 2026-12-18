"""Post-selection test-well detail from saved regional Vp volumes."""
import argparse
import json
from pathlib import Path
import numpy as np
import yaml


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def compare_wells(baseline,ablation,output):
    baseline,ablation,output=map(Path,(baseline,ablation,output))
    for root in (baseline,ablation):
        if read(root/'status.json')['stage']!='complete':raise ValueError('Both selected-checkpoint runs must be complete')
    configs=[yaml.safe_load((root/'requested_config.yaml').read_text()) for root in (baseline,ablation)]
    if configs[0]['data']['pair']!=configs[1]['data']['pair']:raise ValueError('Datasets differ')
    pair=Path(configs[0]['data']['pair']);metadata=read(pair/'pair.json')
    time=np.load(pair/'time_ms.npy');test_indices=np.load(pair/'test_idxs.npy')
    truth=[np.load(pair/f'vp_{role}.npy')[:,0] for role in ('baseline','monitor')]
    masks=[np.load(pair/f'vp_mask_{role}.npy')[:,0].astype(bool) for role in ('baseline','monitor')]
    volumes={}
    for label,root in (('with_l7',baseline),('without_l7',ablation)):
        volumes[label]={name:np.load(root/'prediction'/f'{name}.npy',mmap_mode='r')[:,0]
                        for name in ('vp_base','vp_monitor','delta_vp')}
        if not np.array_equal(np.load(root/'prediction/time_ms.npy'),time):raise ValueError('Time axes differ')
    rows=[];aggregate={label:{name:dict(samples=0,absolute=0.,squared=0.) for name in ('vp_base','vp_monitor','delta_vp')}
                       for label in volumes}
    for index in test_indices:
        well=metadata['wells'][int(index)]
        if well['split']!='test':raise ValueError('Test index refers to another split')
        trace=int(well['trace_index'])
        record=dict(well=Path(well['path']).stem,trace_index=trace,properties={})
        for c,name in enumerate(('vp_base','vp_monitor','delta_vp')):
            target=truth[c][index] if c<2 else truth[1][index]-truth[0][index]
            mask=masks[c][index] if c<2 else masks[0][index]&masks[1][index]
            if not mask.any():raise ValueError('Test well has no paired labels')
            result=dict(samples=int(mask.sum()),time_range_ms=[float(time[mask][0]),float(time[mask][-1])])
            for label in volumes:
                error=volumes[label][name][trace,mask].astype(float)-target[mask].astype(float)
                if not np.isfinite(error).all():raise ValueError('Nonfinite well errors')
                result[label]=dict(mae_m_s=float(abs(error).mean()),rmse_m_s=float(np.sqrt(np.mean(error**2))))
                total=aggregate[label][name]
                total['samples']+=len(error);total['absolute']+=float(abs(error).sum());total['squared']+=float(np.sum(error**2))
            result['mae_improvement_percent']=100*(1-result['without_l7']['mae_m_s']/result['with_l7']['mae_m_s']) if result['with_l7']['mae_m_s'] else None
            record['properties'][name]=result
        rows.append(record)
    validation={}
    for label,root in (('with_l7',baseline),('without_l7',ablation)):
        test=read(root/'training/test_metrics.json')['test']
        validation[label]={}
        for name,total in aggregate[label].items():
            mae=total['absolute']/total['samples'];rmse=(total['squared']/total['samples'])**.5
            if total['samples']!=test[name]['samples']:raise ValueError('Test populations differ')
            discrepancy=mae-test[name]['mae_m_s']
            if abs(discrepancy)>.05:raise ValueError('Saved-volume predictions disagree with selected-checkpoint evaluation')
            validation[label][name]=dict(samples=total['samples'],mae_m_s=mae,rmse_m_s=rmse,
                                         difference_to_checkpoint_test_mae_m_s=discrepancy)
    output.mkdir(parents=True,exist_ok=False)
    report=dict(wells=rows,aggregate_saved_volumes=validation,
        note='All labels on baseline TWT; post-selection only. Minor GPU batch-size rounding can differ from original test evaluation.')
    (output/'per_well_test.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
    for ax,name in zip(axes,('vp_base','vp_monitor','delta_vp')):
        x=np.arange(len(rows))
        for offset,label,title in ((-.18,'with_l7','Com L7'),(.18,'without_l7','Sem L7')):
            ax.bar(x+offset,[r['properties'][name][label]['mae_m_s'] for r in rows],width=.36,label=title)
        ax.set(xticks=x,xticklabels=[r['well'] for r in rows],ylabel='MAE (m/s)',title=name)
        ax.tick_params(axis='x',labelrotation=25);ax.legend()
    fig.suptitle('Poços de teste; checkpoints selecionados exclusivamente pela validação')
    fig.savefig(output/'test_well_mae.png',dpi=140);plt.close(fig)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','ablation','output'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    print(json.dumps(compare_wells(args.baseline,args.ablation,args.output),indent=2))
