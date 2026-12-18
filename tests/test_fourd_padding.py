"""Zero boundary assumption, original-window scoring and differentiable edges."""
import gc
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from seismic_inversion.fourd.model import Inverse4D
from seismic_inversion.fourd.registration import (fixed_masks, registered_forward,
    warp_to_monitor, align_monitor_to_base, boundary_padding)
from seismic_inversion.fourd.engine import train, infer, load_model
from seismic_inversion.fourd.data import PairedData


class PaddingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_encoder_padding_is_physical_zero_and_outputs_keep_original_clock(self):
        model=Inverse4D(17,width=2,parameterization='base_delta',boundary_mode='zero_padding',seismic_zero_value=-.25)
        x=torch.randn(2,2,17); model.set_reference(x[:1]); calls=[]
        handle=model.gru.register_forward_pre_hook(lambda module,args:calls.append(args[0].detach().clone()))
        mask=torch.ones(2,1,17,dtype=torch.bool); mask[...,:5]=False
        out=model(x,change_mask=mask); handle.remove()
        self.assertEqual(model.padding_samples,58)
        self.assertEqual(out['vp'].shape,(2,2,17))
        for encoded in calls:
            self.assertEqual(encoded.shape[1],17+116)
            torch.testing.assert_close(encoded[:,:58],torch.full_like(encoded[:,:58],-.25))
            torch.testing.assert_close(encoded[:,-58:],torch.full_like(encoded[:,-58:],-.25))
        torch.testing.assert_close(model.reference,x[:1])
        self.assertEqual(out['time_shift_ms'][...,:6].abs().sum().item(),0.)
        torch.testing.assert_close(out['time_shift_ms'].diff(dim=-1),out['time_shift_interval_ms'][...,:-1],atol=1e-6,rtol=1e-6)
        self.assertEqual(out['time_shift_interval_ms'][...,-1].abs().sum().item(),0.)

    def test_roi_edges_remain_in_loss_and_padding_never_becomes_observation(self):
        roi=torch.ones(2,2,17,dtype=torch.bool)
        roi[1,...,5:10]=False
        batch=dict(seismic_mask=roi,seismic_context_mask=torch.ones_like(roi))
        valid=fixed_masks(batch,101,12.,2.,'zero_padding')
        self.assertEqual(valid.shape,roi.shape)
        torch.testing.assert_close(valid[:,:1],roi[:,:1])
        self.assertTrue(valid[0].all())
        self.assertEqual(boundary_padding(101,12.,2.),58)
        with self.assertRaises(ValueError):
            fixed_masks(batch,101,12.,2.,'unknown')

    def test_shifted_interfaces_outside_window_can_contribute_back_through_wavelet(self):
        # An interface moved one sample beyond the window still contributes its
        # wavelet side lobe at the original endpoint. It must not be dropped early.
        for direction in (-1,1):
            vp=torch.full((1,2,17),2000.,dtype=torch.double)
            if direction>0:
                vp[..., -1]=2200.
            else:
                vp[...,2:]=2200.
            vp.requires_grad_()
            shift=torch.full((1,1,17),direction*4.,dtype=torch.double,requires_grad=True)
            batch=dict(seismic=torch.zeros_like(vp),seismic_mask=torch.ones_like(vp,dtype=torch.bool))
            output=dict(vp=vp,wavelet=torch.tensor([[[1.,2.,1.]]],dtype=torch.double),
                        time_shift_ms=shift,boundary_mode='zero_padding')
            state=registered_forward(output,batch,2.,6.)
            endpoint=-1 if direction>0 else 0
            self.assertAlmostEqual(state['seismic'][0,1,endpoint].item(),.0625,places=12)
            self.assertTrue(state['valid'].all() and state['window_valid'].all())
            state['seismic'][0,1,endpoint].backward()
            self.assertTrue(vp.grad.isfinite().all() and shift.grad.isfinite().all())
            self.assertGreater(shift.grad.abs().sum().item(),0.)

    def test_padding_warp_uses_zero_not_extrapolated_amplitude(self):
        signal=torch.arange(1.,18.)[None,None]
        shift=torch.full_like(signal,4.)
        warped,valid=warp_to_monitor(signal,shift,2.,padding=8)
        aligned,alignment_valid=align_monitor_to_base(signal,shift,2.,padding=8)
        self.assertTrue(valid.all() and alignment_valid.all())
        torch.testing.assert_close(warped[...,:2],torch.zeros_like(warped[...,:2]))
        torch.testing.assert_close(warped[...,2:],signal[...,:-2])
        torch.testing.assert_close(aligned[...,-2:],torch.zeros_like(aligned[...,-2:]))
        torch.testing.assert_close(aligned[...,:-2],signal[...,2:])

    def test_train_reload_full_window_metrics_and_segy_with_separate_roi(self):
        import test_viewer_pair as fixtures
        from seismic_inversion.viewer.core import SurveyPair,export_pair
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            surveys,records=fixtures.PairTests().fixture_with_extents(root,np.arange(0,34,2),np.arange(0,34,2))
            pair=SurveyPair(*surveys)
            export_pair(pair,root/'pair',wells=records,monitor_curve='VP2024',temporal=False,resample_wells=True)
            config=dict(data=dict(pair=str(root/'pair'),event_registration='learned',label_time_coordinate='baseline',
                                  time_convention='TWT',vp_unit='m/s'),sampling=dict(dt_ms=2.),
                wavelet=dict(duration_s=.2,reference_count=1),model=dict(width=2,parameterization='base_delta'),
                registration=dict(boundary_mode='zero_padding',max_shift_ms=12.,auxiliary_source='synthetic',ncc_window=3),
                training=dict(weights=[1,1,1,1,.01,1,1,1,.1],epochs=2,max_minutes=1,criterion='mse',
                    evaluate_test_after_training=False,seismic_batch=2,labeled_batch=1,cpu_threads=1,seed=31,lr=.0003),
                export=dict(segy=True))
            original=PairedData.dataset
            def no_test(self,split):
                if split=='test':raise AssertionError('Test labels accessed before final evaluation')
                return original(self,split)
            with patch.object(PairedData,'dataset',no_test):
                checkpoint=train(config,root/'training','cpu')
                infer(checkpoint,root/'prediction','cpu',plots=True)
            model,saved=load_model(checkpoint)
            self.assertEqual(model.boundary_mode,'zero_padding')
            self.assertEqual(saved['model_config']['samples'],17)
            result=root/'prediction'
            np.testing.assert_array_equal(np.load(result/'time_ms.npy'),np.arange(0,34,2))
            vp=np.load(result/'vp_base.npy')
            self.assertEqual(vp.shape[-1],17)
            self.assertTrue(np.load(result/'seismic_valid_mask.npy').all())
            roi=np.load(result/'seismic_roi_valid_mask.npy')
            self.assertFalse(roi[:,:1,[0,-1]].any())
            metrics=json.loads((result/'metrics.json').read_text())
            for name in ('baseline','monitor','difference'):
                self.assertEqual(metrics['reconstruction'][name]['samples'],vp.shape[0]*17)
                self.assertLess(metrics['reconstruction_roi'][name]['samples'],vp.shape[0]*17)
            manifest=json.loads((result/'segy/manifest.json').read_text())
            self.assertEqual(len(manifest['products']),15)
            self.assertTrue(all(product['verified'] for product in manifest['products'].values()))
            self.assertEqual(manifest['products']['vp_base']['validity'],'window')
            self.assertEqual(manifest['products']['inversion_roi_mask']['validity'],'roi')
            section=json.loads((result/'section.json').read_text())
            self.assertIn('complete viewer window',section['display_window'])
            self.assertEqual(section['boundary']['padding_samples_each_side'],58)
            gc.collect()


if __name__=='__main__':unittest.main()
