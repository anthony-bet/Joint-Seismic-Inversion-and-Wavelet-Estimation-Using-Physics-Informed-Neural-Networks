"""Physical sign, conservative deposition, inverse-map gradients and native flow."""
import gc
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from seismic_inversion.fourd.registration import (interval_to_shift, physical_residual,
    deposit_interfaces, warp_to_monitor, align_monitor_to_base, fixed_masks, predict,
    registered_physics_terms, registered_forward, local_correlation_error)
from seismic_inversion.fourd.model import Inverse4D
from seismic_inversion.fourd.data import PairedData
from seismic_inversion.fourd.synthetic import make_example
from seismic_inversion.fourd.losses import supervised_terms
from seismic_inversion.fourd.engine import train, infer, load_model


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_product_equivalence_and_velocity_sign(self):
        for monitor in (1800., 2000., 2200.):
            vp = torch.tensor([[[2000.]*8,[monitor]*8]], dtype=torch.double, requires_grad=True)
            delta = torch.full((1,1,8),2*(2000/monitor-1),dtype=torch.double,requires_grad=True)
            a,b,r = physical_residual(vp,delta,2.)
            torch.testing.assert_close(r,torch.zeros_like(r),atol=1e-14,rtol=0)
            torch.testing.assert_close(r,b*(a-1/b),atol=1e-14,rtol=0)
            (r.sum()).backward()
            self.assertTrue(vp.grad.isfinite().all() and delta.grad.isfinite().all())
        with self.assertRaises(ValueError):
            physical_residual(vp.detach(),torch.full_like(delta,-2.),2.)

    def test_interface_amplitude_and_delay_before_convolution(self):
        rc = torch.zeros(1,1,40,dtype=torch.double); rc[...,10]=1.; rc[...,20]=-.3
        shift = torch.arange(40,dtype=torch.double)[None,None]*.07
        deposited = deposit_interfaces(rc,shift,2.)
        self.assertAlmostEqual(deposited.sum().item(),rc.sum().item(),places=14)
        grid = torch.arange(40,dtype=torch.double)
        self.assertAlmostEqual((deposited*grid).sum().item(),10.35-.3*20.7,places=13)
        torch.testing.assert_close(deposit_interfaces(rc,torch.zeros_like(shift),2.),rc)
        fractional = torch.full_like(shift,.37,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda s:deposit_interfaces(rc,s,2.),(fractional,),atol=1e-5))

    def test_inverse_warp_direction_and_gradients(self):
        signal = torch.arange(20,dtype=torch.double)[None,None].sin()
        shift = torch.full_like(signal,4.)
        delayed,valid = warp_to_monitor(signal,shift,2.)
        torch.testing.assert_close(delayed[...,2:],signal[...,:-2])
        self.assertFalse(valid[...,:2].any())
        aligned,mask = align_monitor_to_base(delayed,shift,2.)
        torch.testing.assert_close(aligned[...,:-2],signal[...,:-2])
        self.assertFalse(mask[...,-2:].any())
        fractional = torch.full_like(signal,.43,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda s:warp_to_monitor(signal,s,2.)[0],(fractional,),atol=1e-5))
        self.assertTrue(torch.autograd.gradcheck(lambda s:align_monitor_to_base(signal,s,2.)[0],(fractional,),atol=1e-5))

    def test_two_inputs_signed_delta_and_context_anchor(self):
        model = Inverse4D(181,width=2,parameterization='base_delta',max_shift_ms=6.)
        x = torch.randn(2,2,181); model.set_reference(x[:1])
        support = torch.ones(2,1,181,dtype=torch.bool); support[...,:30]=False
        out = model(x,change_mask=support)
        self.assertTrue((out['vp'] > 0).all())
        torch.testing.assert_close(out['vp_monitor'],out['vp_base']+out['delta_vp'])
        self.assertEqual(out['time_shift_ms'][...,:31].abs().sum().item(),0)
        self.assertEqual(out['delta_vp'][...,:30].abs().sum().item(),0)
        torch.testing.assert_close(out['time_shift_ms'].diff(dim=-1),out['time_shift_interval_ms'][...,:-1],atol=1e-6,rtol=1e-6)
        self.assertLess(out['time_shift_ms'].abs().max().item(),6.00001)
        self.assertTrue((2+out['time_shift_interval_ms'] > 1.49).all())
        torch.testing.assert_close(model(x[:1])['wavelet'],out['wavelet'],atol=0,rtol=0)
        with self.assertRaises(ValueError):
            model(torch.zeros(1,3,181))

    def test_masks_fixed_and_correlation_amplitude_tolerance(self):
        roi = torch.zeros(1,2,181,dtype=torch.bool); roi[...,65:115]=True
        batch = dict(seismic_mask=roi,seismic_context_mask=torch.ones_like(roi))
        valid = fixed_masks(batch,101,6.,2.)
        self.assertTrue(valid.any())
        batch['seismic_context_mask'][...,60]=False
        with self.assertRaises(ValueError):
            fixed_masks(batch,101,6.,2.)
        signal = torch.arange(50.)[None,None].sin()
        mask = torch.ones_like(signal,dtype=torch.bool)
        self.assertLess(local_correlation_error(signal*2,signal,mask).item(),1e-6)
        self.assertGreater(local_correlation_error(-signal,signal,mask).item(),1.99)
        self.assertAlmostEqual(local_correlation_error(signal*0,signal,mask).item(),1.)

    def test_direct_contrast_labels_without_warp(self):
        pred = torch.tensor([[[2000.,2100.],[2050.,2150.]]],requires_grad=True)
        labels = pred.detach().clone(); mask = torch.ones_like(pred,dtype=torch.bool)
        labels[...,-1]=float('nan'); mask[...,-1]=False
        terms = supervised_terms({'vp':pred},{'vp':labels,'vp_mask':mask},[100,100],'mae',delta_vp_scale=10.)
        self.assertEqual(sum(terms.values()).item(),0.)
        sum(terms.values()).backward(); self.assertTrue(pred.grad.isfinite().all())

    def test_cumulative_shift_remains_after_altered_intervals(self):
        interval = torch.tensor([[[0.,0.,-.1,-.1,0.,0.,-.2,0.,0.]]])
        expected = torch.tensor([[[0.,0.,0.,-.1,-.2,-.2,-.2,-.4,-.4]]])
        torch.testing.assert_close(interval_to_shift(interval),expected)

    def test_native_monitor_and_auxiliary_gradient_routes(self):
        torch.manual_seed(31)
        model = Inverse4D(181,width=2,parameterization='base_delta',max_shift_ms=6.)
        x = torch.randn(2,2,181); model.set_reference(x[:1])
        batch = dict(input=x,seismic=torch.randn(2,2,181)*.02,
                     seismic_mask=torch.ones(2,2,181,dtype=torch.bool))
        out = predict(model,batch)
        options = dict(max_shift_ms=6.,auxiliary_source='observed')
        terms,_,_ = registered_physics_terms(out,batch,2.,.02,difference_scale=.01,options=options)
        for parameter in (model.vp_head.weight,model.shift_head[-1].weight,model.wavelet_head[-1].weight):
            grad = torch.autograd.grad(terms['L4'],parameter,retain_graph=True)[0]
            self.assertTrue(grad.isfinite().all()); self.assertGreater(grad.abs().sum().item(),0)
        self.assertIsNone(torch.autograd.grad(terms['L9'],model.vp_head.weight,allow_unused=True,retain_graph=True)[0])
        options['auxiliary_source']='synthetic'
        terms,_,_ = registered_physics_terms(out,batch,2.,.02,difference_scale=.01,options=options)
        grad = torch.autograd.grad(terms['L9'],model.vp_head.weight)[0]
        self.assertTrue(grad.isfinite().all()); self.assertGreater(grad.abs().sum().item(),0)

    def test_native_train_infer_without_test_selection_and_no_roi_reset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); config = make_example(root/'fixture',native=True)
            config['training'].update(evaluate_test_after_training=False,
                loss_balancing=dict(method='relobralo',warmup_steps=0,update_every=1))
            data = PairedData(config)
            self.assertEqual(data.item(0)['input'].shape,(2,181))
            self.assertEqual(data.normalization['contrast_kind'],'delta_vp')
            del data; gc.collect()
            original = PairedData.dataset
            def no_test(self,split):
                if split == 'test':
                    raise AssertionError('Pilot accessed test dataset')
                return original(self,split)
            with patch.object(PairedData,'dataset',no_test):
                checkpoint = train(config,root/'training','cpu')
                result = infer(checkpoint,root/'prediction','cpu',plots=True)
            meta = json.loads((result/'metadata.json').read_text())
            self.assertEqual(meta['coordinates']['vp_monitor'],'baseline')
            self.assertEqual(meta['coordinates']['seismic_monitor_estimated'],'native_monitor')
            shift = np.load(result/'time_shift_ms.npy'); interval = np.load(result/'time_shift_interval_ms.npy')
            np.testing.assert_allclose(np.diff(shift,axis=-1),interval[...,:-1],atol=1e-6,rtol=1e-6)
            self.assertTrue((result/'registration_x_twt.png').exists())
            self.assertFalse((result/'tau_vp.npy').exists())
            saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
            manifest = json.loads((root/'training/manifest.json').read_text())
            self.assertIn('bounded continuous S',manifest['shift'])
            self.assertNotIn('expm1',manifest['shift'])
            self.assertEqual(len(saved['effective_weights']),9)
            self.assertGreater(saved['loss_balancing_state']['updates'],0)
            gc.collect()


if __name__ == '__main__':
    unittest.main()
