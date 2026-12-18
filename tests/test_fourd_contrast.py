"""Paired Vp supervision addresses a real amplitude-operator null direction."""
import gc
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from seismic_inversion.fourd.data import PairedData
from seismic_inversion.fourd.engine import evaluate, train, infer
from seismic_inversion.fourd.losses import supervised_terms
from seismic_inversion.fourd.physics import vp_seismic, tau_residual
from seismic_inversion.fourd.synthetic import make_example


class ContrastTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_seismic_null_direction_is_penalized_by_paired_labels(self):
        base = torch.arange(2000., 2200., 10., dtype=torch.float64)[None, None]
        truth = torch.cat((base, base*1.02), dim=1)
        pred = truth.clone(); pred[:, 1] *= 1.1; pred.requires_grad_()
        wavelet = torch.tensor([[[.3, 1., -.5]]], dtype=torch.float64)
        torch.testing.assert_close(vp_seismic(pred, wavelet)[1], vp_seismic(truth, wavelet)[1], atol=1e-12, rtol=0)
        shift = 2*(pred[:, :1]/pred[:, 1:]-1)
        torch.testing.assert_close(tau_residual(pred, shift, 2.)[2], torch.zeros_like(shift), atol=1e-12, rtol=0)
        terms = supervised_terms({'vp': pred}, {'vp': truth, 'vp_mask': torch.ones_like(truth, dtype=torch.bool)},
                                 [100., 100.], 'mae', log_ratio_scale=.02)
        self.assertAlmostEqual(terms['L8'].item(), np.log(1.1)/.02, places=10)
        mse = supervised_terms({'vp': pred}, {'vp': truth, 'vp_mask': torch.ones_like(truth, dtype=torch.bool)},
                               [100., 100.], 'mse', log_ratio_scale=.02)
        self.assertAlmostEqual(mse['L8'].item(), (np.log(1.1)/.02)**2, places=9)
        terms['L8'].backward()
        self.assertTrue(pred.grad.isfinite().all())
        self.assertGreater(pred.grad[:, 0].abs().sum().item(), 0)
        self.assertGreater(pred.grad[:, 1].abs().sum().item(), 0)

    def test_invalid_unpaired_labels_never_enter_logarithms(self):
        pred = torch.full((1, 2, 4), 2000., requires_grad=True)
        labels = pred.detach().clone(); labels[..., -1] = float('nan')
        mask = torch.ones_like(labels, dtype=torch.bool); mask[..., -1] = False
        mask[:, 1, 1] = False; labels[:, 1, 1] = 0
        terms = supervised_terms({'vp': pred}, {'vp': labels, 'vp_mask': mask}, [100, 100], 'mse', .02)
        self.assertEqual(terms['L8'].item(), 0)
        sum(terms.values()).backward()
        self.assertTrue(pred.grad.isfinite().all())

    def test_joint_validation_can_reject_better_absolute_but_wrong_contrast(self):
        class Fixed(torch.nn.Module):
            def __init__(self, a, b):
                super().__init__()
                self.v = torch.tensor([[[a, a], [b, b]]])
            def estimate_wavelet(self):
                return {}
            def forward(self, x, state):
                return {'vp': self.v.expand(len(x), -1, -1)}
        dataset = [{'input': torch.zeros(3, 2), 'vp': torch.full((2, 2), 2000.),
                    'vp_mask': torch.ones(2, 2, dtype=torch.bool)}]
        norm = {'vp_scales': [100., 100.], 'log_vp_ratio_scale': .02, 'log_vp_ratio_samples': 1}
        a = evaluate(Fixed(2010., 2030.), dataset, norm, 1, 'cpu', 'mae', [1]*7)
        b = evaluate(Fixed(2025., 2025.), dataset, norm, 1, 'cpu', 'mae', [1]*7)
        self.assertLess(a['selection_loss'], b['selection_loss'])
        a = evaluate(Fixed(2010., 2030.), dataset, norm, 1, 'cpu', 'mae', [1]*8)
        b = evaluate(Fixed(2025., 2025.), dataset, norm, 1, 'cpu', 'mae', [1]*8)
        self.assertGreater(a['selection_loss'], b['selection_loss'])

    def test_scale_train_only_and_eight_loss_flow_without_test_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = make_example(root/'data')
            config['training']['weights'].append(1.)
            config['training']['evaluate_test_after_training'] = False
            config['training']['seismic_trace_limit'] = 3
            data = PairedData(config)
            norm = data.normalization.copy()
            self.assertGreater(norm['log_vp_ratio_samples'], 0)
            del data; gc.collect()
            path = root/'data/monitor/labeled_impedance.npy'
            values = np.load(path); values[2:] *= 1.1; np.save(path, values)
            data = PairedData(config)
            self.assertEqual(norm, data.normalization)
            del data; gc.collect()
            original = PairedData.dataset
            def no_test(self, split):
                if split == 'test':
                    raise AssertionError('Pilot must not evaluate test labels')
                return original(self, split)
            with patch.object(PairedData, 'dataset', no_test):
                checkpoint = train(config, root/'training', 'cpu')
            self.assertFalse((root/'training/test_metrics.json').exists())
            self.assertFalse(json.loads((root/'training/test_evaluation.json').read_text())['executed'])
            result = infer(checkpoint, root/'prediction', 'cpu', plots=False)
            self.assertTrue(np.isfinite(np.load(result/'time_shift_interval_ms.npy')).all())
            gc.collect()


if __name__ == '__main__':
    unittest.main()
