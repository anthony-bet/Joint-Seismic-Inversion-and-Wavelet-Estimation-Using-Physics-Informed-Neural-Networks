import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from seismic_inversion.fourd.data import PairedData
from seismic_inversion.fourd.model import Inverse4D
from seismic_inversion.fourd.physics import convolve_same, vp_seismic, seismic_valid_mask, tau_residual
from seismic_inversion.fourd.losses import (masked_error, cosine_distance, supervised_terms,
                                           physics_terms, total_loss)
from seismic_inversion.fourd.synthetic import make_example
from seismic_inversion.fourd.engine import train, infer, load_model, eligible_indices


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_true_convolution_and_vp_coefficient(self):
        impulse = torch.zeros(1, 1, 11); impulse[..., 5] = 1
        w = torch.tensor([[[1., 2., -3.]]])
        result = convolve_same(impulse, w)
        torch.testing.assert_close(result[..., 4:7], w)
        vp = torch.full((1, 1, 11), 2000.)
        rc, s = vp_seismic(vp, w)
        self.assertEqual(float(s.abs().sum()), 0)
        vp[..., 6:] = 2020
        rc, s = vp_seismic(vp, w)
        self.assertAlmostEqual(rc[0, 0, 5].item(), .00625)
        torch.testing.assert_close(s, result*.00625)

    def test_mask_footprint_and_interval_sign(self):
        m = seismic_valid_mask(torch.ones(1, 2, 11, dtype=torch.bool), 3)
        self.assertTrue(m[..., 1:9].all())
        self.assertFalse(m[..., [0, 9, 10]].any())
        vp = torch.tensor([[[2000.]*11, [2200.]*11]], dtype=torch.float64, requires_grad=True)
        shift = torch.full((1, 1, 11), 2*(2000/2200-1), dtype=torch.float64, requires_grad=True)
        tau, ts, r = tau_residual(vp, shift, 2.)
        torch.testing.assert_close(r, torch.zeros_like(r), atol=1e-14, rtol=0)
        self.assertTrue((tau > 0).all())
        r.sum().backward()
        self.assertTrue(vp.grad.isfinite().all() and shift.grad.isfinite().all())
        with self.assertRaises(ValueError):
            tau_residual(vp, shift.detach()*0-2, 2.)

    def test_masked_errors_and_cosine(self):
        p = torch.tensor([[[1., -1., 0., 1.]]], requires_grad=True)
        target = p.detach().clone(); target[..., -1] = float('nan')
        mask = torch.tensor([[[True, True, True, False]]])
        self.assertEqual(masked_error(p, target, mask).item(), 0)
        self.assertAlmostEqual(cosine_distance(p, target, mask).item(), 0, places=6)
        self.assertAlmostEqual(cosine_distance(-p, target, mask).item(), 2, places=6)
        zero = masked_error(p, target, mask & False, 'mse')
        zero.backward(); self.assertTrue(p.grad.isfinite().all())
        p2 = p.detach().clone().requires_grad_(True)
        cosine_distance(p2, torch.ones_like(p2), mask).backward()
        self.assertTrue(p2.grad.isfinite().all())

    def test_operator_gradcheck_and_loss_choices(self):
        vp = (torch.rand(1, 2, 7, dtype=torch.float64)*100 + 2000).requires_grad_()
        wavelet = torch.randn(1, 1, 3, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda v, w: vp_seismic(v, w)[1],
                                                (vp, wavelet), atol=1e-5))
        a = torch.tensor([[[1., 3.]]])
        b = torch.zeros_like(a); mask = torch.ones_like(a, dtype=torch.bool)
        self.assertEqual(masked_error(a, b, mask, 'mae').item(), 2)
        self.assertEqual(masked_error(a, b, mask, 'mse').item(), 5)


class FlowTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = make_example(self.root/'data')

    def tearDown(self):
        # Windows memory maps must be gone before TemporaryDirectory cleanup.
        import gc
        gc.collect()
        self.temp.cleanup()

    def test_pairing_splits_normalization_and_rejections(self):
        data = PairedData(self.config)
        self.assertEqual(set(data.train_indices), {0, 1, 4, 5, 6, 7})
        a, b = data.surveys
        np.testing.assert_allclose(b.xy[data.monitor_order], a.xy)
        x = data.item(0)['input']
        torch.testing.assert_close(x[2], x[1]-x[0], atol=1e-6, rtol=1e-6)
        stats = data.normalization.copy()
        del data, a, b
        path = Path(self.config['data']['monitor'])/'labeled_impedance.npy'
        v = np.load(path); v[2:] *= 10; np.save(path, v)
        # Held-out Vp cannot affect training normalization.
        other = PairedData(self.config)
        self.assertEqual(stats, other.normalization)
        del other
        path = Path(self.config['data']['monitor'])/'metadata.json'
        meta = json.loads(path.read_text()); meta['wells'][0]['split'] = 'test'
        path.write_text(json.dumps(meta))
        # Keep split arrays internally valid, so the rejection is cross-survey.
        for split in ('train', 'val', 'test'):
            np.save(path.parent/f'{split}_idxs.npy', np.array([
                i for i, w in enumerate(meta['wells']) if w['split'] == split], dtype=np.int64))
        with self.assertRaises(ValueError):
            PairedData(self.config)

    def test_heads_loss_gradients_reference_invariance(self):
        data = PairedData(self.config)
        model = Inverse4D(data.samples, width=2)
        model.set_reference(torch.stack([data.item(i)['input'] for i in (0, 7)]))
        x = torch.stack([data.item(i)['input'] for i in (0, 1)])
        out = model(x)
        self.assertEqual(out['vp'].shape, (2, 2, data.samples))
        self.assertTrue((out['vp'] > 0).all())
        torch.testing.assert_close(out['wavelet'], model(x[:1])['wavelet'], rtol=0, atol=0)
        # Same target trace independent of its co-batch, even in training.
        torch.testing.assert_close(out['vp'][:1], model(x[:1])['vp'], atol=1e-3, rtol=1e-6)
        from torch.utils.data import DataLoader
        label = next(iter(DataLoader(data.dataset('train'), batch_size=2)))
        batch = next(iter(DataLoader(data.dataset('unlabeled'), batch_size=2)))
        terms = supervised_terms(model(label['input']), label, data.normalization['vp_scales'], 'mse')
        physical, _, _ = physics_terms(model(batch['input']), batch, 2., data.normalization['seismic_std'], 'mse',
                                       difference_scale=data.normalization['seismic_difference_scale'])
        terms.update(physical)
        for parameter in (model.vp_head.weight, model.wavelet_head[-1].weight):
            gradient = torch.autograd.grad(terms['L7'], parameter, retain_graph=True)[0]
            self.assertTrue(gradient.isfinite().all())
            self.assertGreater(gradient.abs().sum().item(), 0)
        total_loss(terms, [1]*7).backward()
        for name in ('vp_head', 'shift_head', 'wavelet_head', 'cnn'):
            grads = [p.grad for p in getattr(model, name).parameters()]
            self.assertTrue(all(g is not None and g.isfinite().all() for g in grads), name)
            self.assertGreater(sum(g.abs().sum().item() for g in grads), 0, name)
        del data

    def test_train_reload_and_all_trace_inference(self):
        self.config['export'] = {'segy': True}
        ckpt = train(self.config, self.root/'run', 'cpu')
        model, saved = load_model(ckpt)
        self.assertEqual(saved['epoch'] in (1, 2), True)
        self.assertTrue(set(saved['reference_indices']).isdisjoint({2, 3}))
        # Synthetic fixture has no original SEG-Y; test automatic dispatch here,
        # and actual geometry/sample round-trips in test_fourd_segy.py.
        with patch('seismic_inversion.fourd.segy_export.export_prediction_segy') as export:
            path = infer(ckpt, self.root/'prediction', 'cpu', 3, plots=False)
        export.assert_called_once_with(path)
        result = np.load(path/'vp_base.npy')
        self.assertEqual(result.shape, (8, 1, 181))
        self.assertTrue(np.isfinite(result).all())
        cumulative = np.load(path/'time_shift_ms.npy')
        interval = np.load(path/'time_shift_interval_ms.npy')
        self.assertEqual(cumulative.shape, result.shape)
        np.testing.assert_array_equal(cumulative[..., 0], 0)
        np.testing.assert_allclose(np.diff(cumulative, axis=-1), interval[..., :-1], atol=1e-5, rtol=1e-5)
        meta = json.loads((path/'metadata.json').read_text())
        self.assertEqual(meta['time_shift']['datum_ms'], 0.)
        self.assertTrue(np.load(path/'time_shift_valid_mask.npy').all())
        with patch('seismic_inversion.fourd.segy_export.export_prediction_segy') as export:
            path2 = infer(ckpt, self.root/'prediction2', 'cpu', 1, plots=False)
        export.assert_called_once_with(path2)
        np.testing.assert_allclose(result, np.load(path2/'vp_base.npy'), atol=.002, rtol=1e-6)
        np.testing.assert_array_equal(np.load(path/'wavelet.npy'), np.load(path2/'wavelet.npy'))
        with self.assertRaises(FileExistsError):
            train(self.config, self.root/'run', 'cpu')

    def test_impedance_rejected_and_roi_context_preserved(self):
        for channel in ('baseline', 'monitor'):
            path = Path(self.config['data'][channel])
            mask = np.zeros((8, 1, 181), dtype=bool); mask[..., 85:95] = True
            np.save(path/'seismic_mask.npy', mask)
            meta = json.loads((path/'metadata.json').read_text())
            meta['temporal_filter'] = False
            (path/'metadata.json').write_text(json.dumps(meta))
        data = PairedData(self.config)
        self.assertGreater(len(eligible_indices(data, 101)), 0)
        sample = data.item(0)
        self.assertTrue(sample['seismic_context_mask'].all())
        self.assertEqual(sample['seismic_mask'].sum().item(), 20)
        del data
        path = Path(self.config['data']['baseline'])/'metadata.json'
        meta = json.loads(path.read_text()); meta['wells'][0]['unit'] = 'kg/(m2.s)'
        meta['wells'][0]['curve'] = 'Ip2013'; path.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, 'export Vp'):
            PairedData(self.config)


if __name__ == '__main__':
    unittest.main()
