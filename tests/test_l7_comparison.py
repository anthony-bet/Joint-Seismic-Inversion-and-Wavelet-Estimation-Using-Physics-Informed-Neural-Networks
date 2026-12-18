"""Scientific comparison guards: only L7 changes, metric direction, absolute TWT/XY."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import segyio
import yaml
import test_viewer as fixtures

spec=importlib.util.spec_from_file_location('l7_comparison',Path('scripts/compare-l7-ablation.py'))
comparison=importlib.util.module_from_spec(spec);spec.loader.exec_module(comparison)
well_spec=importlib.util.spec_from_file_location('l7_wells',Path('scripts/compare-l7-wells.py'))
wells=importlib.util.module_from_spec(well_spec);well_spec.loader.exec_module(wells)


class L7ComparisonTests(unittest.TestCase):
    def test_config_diff_detects_exact_weight_and_other_confounders(self):
        baseline=dict(training=dict(seed=31,weights=[1,1,1,1,.01,1,1,1,.1]),data=dict(pair='same'))
        ablation=copy.deepcopy(baseline);ablation['training']['weights'][6]=0
        self.assertEqual(comparison.config_changes(baseline,ablation),['training.weights[6]'])
        ablation['training']['seed']=73
        self.assertEqual(comparison.config_changes(baseline,ablation),['training.seed','training.weights[6]'])

    def test_metric_direction_and_degenerate_baseline(self):
        row=comparison.metric_change('mae',100.,80.)
        self.assertEqual(row['delta'],-20.)
        self.assertEqual(row['improvement_percent'],20.)
        self.assertEqual(row['better'],'without_l7')
        row=comparison.metric_change('r2',-.1,.2,higher_is_better=True)
        self.assertEqual(row['better'],'without_l7')
        self.assertIsNone(row['improvement_percent'])
        self.assertIsNone(comparison.metric_change('mae',0.,1.)['improvement_percent'])
        self.assertIsNone(comparison.metric_change('mae',None,1.)['delta'])

    def test_well_labels_cannot_be_read_while_ablation_is_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for label,stage in (('baseline','complete'),('ablation','training')):
                (root/label).mkdir();comparison.save_json(root/label/'status.json',dict(stage=stage))
            with patch.object(wells.np,'load',side_effect=AssertionError('Premature test-label read')):
                with self.assertRaisesRegex(ValueError,'must be complete'):
                    wells.compare_wells(root/'baseline',root/'ablation',root/'output')

    def test_well_rows_map_to_canonical_traces_and_use_each_label_mask(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);pair=root/'pair';pair.mkdir();t=np.arange(5)*2.
            records=[dict(path=f'well{i}.las',split='train' if i==0 else 'test',trace_index=trace) for i,trace in enumerate((3,0,2))]
            comparison.save_json(pair/'pair.json',dict(wells=records))
            vp=2000+np.arange(3)[:,None,None]*100+np.arange(5)[None,None]*20
            mb=np.ones((3,1,5),dtype=bool);mm=mb.copy();mb[2,0,:2]=False;mm[1,0,2]=False
            for name,value in dict(time_ms=t,test_idxs=np.array([1,2]),vp_baseline=vp,vp_monitor=vp+50,vp_mask_baseline=mb,vp_mask_monitor=mm).items():
                np.save(pair/f'{name}.npy',value)
            counts=dict(vp_base=int(mb[1:].sum()),vp_monitor=int(mm[1:].sum()),delta_vp=int((mb[1:]&mm[1:]).sum()))
            for label,eb,em in (('baseline',2.,5.),('ablation',1.,3.)):
                run=root/label;(run/'training').mkdir(parents=True);(run/'prediction').mkdir()
                comparison.save_json(run/'status.json',dict(stage='complete'))
                (run/'requested_config.yaml').write_text(yaml.safe_dump(dict(data=dict(pair=str(pair)))))
                arrays={name:np.zeros((4,1,5),dtype=float) for name in counts}
                for i,record in enumerate(records):
                    trace=record['trace_index'];arrays['vp_base'][trace]=vp[i]+eb;arrays['vp_monitor'][trace]=vp[i]+50+em
                    arrays['delta_vp'][trace]=50+em-eb
                for name,value in arrays.items():np.save(run/'prediction'/f'{name}.npy',value)
                np.save(run/'prediction/time_ms.npy',t)
                comparison.save_json(run/'training/test_metrics.json',dict(test={name:dict(samples=counts[name],mae_m_s=error)
                    for name,error in (('vp_base',eb),('vp_monitor',em),('delta_vp',em-eb))}))
            report=wells.compare_wells(root/'baseline',root/'ablation',root/'output')
            self.assertEqual([row['trace_index'] for row in report['wells']],[0,2])
            self.assertEqual(report['wells'][0]['properties']['vp_monitor']['samples'],4)
            self.assertEqual(report['wells'][1]['properties']['vp_base']['samples'],3)
            self.assertEqual(report['wells'][0]['properties']['delta_vp']['without_l7']['mae_m_s'],2.)

    def test_reference_matches_shuffled_geometry_and_absolute_times(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);survey=fixtures.ViewerTests().fixture(root)
            path=root/'reference.sgy'
            with survey.open() as source,segyio.create(str(path),self.spec(source)) as target:
                target.bin=source.bin
                for i in range(survey.n):
                    target.header[i]=source.header[i]
                    target.trace[i]=np.arange(5,dtype=np.float32)*.1+i
            order=np.array([4,0,3,2,1,5]);t=np.array([2.,4.,6.])
            values,info,header=comparison.read_reference(path,survey.xy[order],t,[73,77],1e-4)
            np.testing.assert_allclose(values,order[:,None]+np.array([.1,.2,.3]),atol=3e-7)
            self.assertEqual(info['max_xy_distance'],0.)
            expected=np.broadcast_to(np.array([0.,.1,.2]),values.shape)
            relative=values.astype(float)-values[:,:1].astype(float)
            scores=comparison.scores(expected,relative,np.ones_like(values,dtype=bool))
            self.assertLess(scores['rmse_ms'],3e-7)
            with self.assertRaisesRegex(ValueError,'absolute TWT'):
                comparison.read_reference(path,survey.xy,t+1,[73,77],1e-4)
            with self.assertRaisesRegex(ValueError,'uniquely'):
                comparison.read_reference(path,np.repeat(survey.xy[:1],2,axis=0),t,[73,77],1e-4)

    def test_complete_comparison_reports_and_figures_on_controlled_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);pair=root/'pair';pair.mkdir()
            time=np.arange(5)*2.;xy=np.column_stack((np.arange(3)*25.,np.zeros(3)))
            signal=np.arange(15,dtype=np.float32).reshape(3,1,5)/10
            roi=np.zeros((3,1,5),dtype=bool);roi[...,1:4]=True
            for name,value in dict(time_ms=time,xy=xy,seismic_mask=roi,seismic_baseline=signal,seismic_monitor=signal+.2).items():
                np.save(pair/f'{name}.npy',value)
            for label,weight,error in (('baseline',1.,2.),('ablation',0.,1.5)):
                run=root/label;training=run/'training';pred=run/'prediction';snapshot=run/'source_snapshot/fourd'
                training.mkdir(parents=True);pred.mkdir();snapshot.mkdir(parents=True);(pred/'segy').mkdir()
                (snapshot/'same.py').write_text('same numerical code')
                config=dict(data=dict(pair=str(pair)),training=dict(weights=[1,1,1,1,.01,1,weight,1,.1],seed=31,max_minutes=60))
                (run/'requested_config.yaml').write_text(yaml.safe_dump(config))
                comparison.save_json(run/'status.json',dict(stage='complete',completed_at='2026-11-23T13:00:00-03:00'))
                manifest=dict(normalization=dict(seismic_std=1.),train_indices=[0],reference_indices=[0],
                    splits=dict(train=[0],val=[1],test=[2]),boundary=dict(mode='zero_padding'),torch='same',numpy='same',python='same',gpu='same')
                comparison.save_json(training/'manifest.json',manifest)
                rows=[dict(epoch=i,steps=i*10,elapsed_s=i*30,validation_loss=error+i-1,lambda_L7=weight,
                    weighted_L7=weight*.2,L7=.2,L8=.3,L6=.01) for i in (1,2)]
                with (training/'metrics.csv').open('w',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                prop=dict(samples=3,mae_m_s=error,rmse_m_s=error*2,r2_samplewise=.5,pcc_trace_mean=.8)
                comparison.save_json(training/'test_metrics.json',dict(best_epoch=1,test=dict(vp_base=prop,vp_monitor=prop,delta_vp=prop,selection_loss=error)))
                comparison.save_json(training/'wandb_run.json',dict(id=label,url='https://example.com/'+label))
                comparison.save_json(training/'selected_weights.json',dict(last_used_weights=config['training']['weights']))
                reconstruction={key:dict(samples=15,mae=error,rmse=error*2) for key in ('baseline','monitor','difference')}
                comparison.save_json(pred/'metrics.json',dict(reconstruction=reconstruction,reconstruction_roi=reconstruction,physical_residual=dict(mae=.01,rmse=.02)))
                comparison.save_json(pred/'metadata.json',dict(complete=True))
                comparison.save_json(pred/'segy/manifest.json',dict(complete=True,products={str(i):dict(verified=True) for i in range(15)}))
                for name,value in dict(xy=xy,time_ms=time,vp_base=2800+signal*100,vp_monitor=2850+signal*100,
                    delta_vp=50+signal,time_shift_ms=signal*.1,time_shift_interval_ms=signal*.01,
                    seismic_base_estimated=signal+error*.01,seismic_monitor_estimated=signal+.2+error*.01,
                    seismic_valid_mask=np.ones((3,2,5),dtype=bool),seismic_roi_valid_mask=np.repeat(roi,2,axis=1),
                    time_shift_valid_mask=np.ones_like(roi),aligned_seismic_valid_mask=np.ones_like(roi),
                    wavelet=np.array([[[-1.,0.,1.]]]),wavelet_time_ms=np.array([-2.,0.,2.]),
                    frequency_hz=np.array([0.,166.666]),amplitude_spectrum=np.array([[[0.,1.]]])).items():
                    np.save(pred/f'{name}.npy',value)
            output=root/'comparison';output.mkdir()
            report=comparison.compare(root/'baseline',root/'ablation',output,section_y=0.)
            self.assertEqual(len(report['images']),5)
            self.assertTrue(all(Path(path).is_file() for path in report['images'].values()))
            first=report['metrics'][0]
            self.assertEqual(first['improvement_percent'],25.)
            self.assertEqual(report['checks']['config_differences'],['training.weights[6]'])
            self.assertTrue((output/'metrics.csv').is_file() and (output/'comparison.json').is_file())

    @staticmethod
    def spec(source):
        spec=segyio.spec();spec.format=5;spec.tracecount=source.tracecount;spec.samples=source.samples
        return spec


if __name__=='__main__':unittest.main()
