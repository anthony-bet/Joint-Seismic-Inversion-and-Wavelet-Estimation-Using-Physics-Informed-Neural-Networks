"""L7 sensitivity, common support, training-only scaling and zero-difference safety."""
from pathlib import Path
import gc
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from seismic_inversion.fourd.data import PairedData
from seismic_inversion.fourd.losses import physics_terms, total_loss
from seismic_inversion.fourd.synthetic import make_example


class DifferenceLossTests(unittest.TestCase):
    def test_small_individual_errors_do_not_hide_difference_error(self):
        # Individually: error=.04 / scale=10 -> .004. Difference: error=.08 / .1 -> .8.
        observed = torch.tensor([[[10.]*9, [10.1]*9]], dtype=torch.float64)
        predicted = torch.tensor([[[10.04]*9, [10.06]*9]], dtype=torch.float64)
        mask = torch.ones_like(observed, dtype=torch.bool)
        mask[:, 1, 4] = False
        predicted[:, 1, 4] = 1e6  # outside shared convolution support; must not affect L7
        predicted.requires_grad_()
        output = {'vp': torch.ones_like(predicted)*3000, 'wavelet': torch.ones(1, 1, 1),
                  'amplitude': torch.ones(1, 1, 2), 'time_shift_interval_ms': torch.zeros(1, 1, 9)}
        batch = {'seismic': observed, 'seismic_mask': mask}
        for kind, expected in (('mae', .8), ('mse', .64)):
            with self.subTest(kind=kind), patch('seismic_inversion.fourd.losses.vp_seismic',
                    return_value=(torch.zeros_like(predicted), predicted)):
                terms, diagnostics, _ = physics_terms(output, batch, 2., 10., kind,
                    cosine_weight=0, difference_scale=.1)
                self.assertAlmostEqual(terms['L7'].item(), expected, places=8)
                self.assertLess(terms['L3'].item(), .005)
                self.assertLess(terms['L4'].item(), .005)
                self.assertAlmostEqual(diagnostics['seismic_mae_difference'].item(), .08, places=8)
        terms['L7'].backward()
        self.assertTrue(predicted.grad.isfinite().all())
        self.assertEqual(predicted.grad[0, 1, 4].item(), 0)
        self.assertGreater(predicted.grad[0, 0].abs().sum().item(), 0)
        self.assertGreater(predicted.grad[0, 1].abs().sum().item(), 0)
        terms.update(L1=torch.tensor(0.), L2=torch.tensor(0.))
        legacy = total_loss(terms, [1]*6)
        self.assertAlmostEqual(total_loss(terms, [1]*7).item(), legacy.item()+terms['L7'].item())
        with self.assertRaises(ValueError):
            total_loss(terms, [1]*6+[float('nan')])

    def test_difference_scale_uses_common_training_samples_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = make_example(root/'data')
            # Asymmetric masks: values outside their intersection must be excluded.
            mask_path = root/'data/monitor/seismic_mask.npy'
            mask = np.load(mask_path); mask[..., :12] = False; np.save(mask_path, mask)
            data = PairedData(config)
            difference = []
            for i in data.train_indices:
                x, m = data.raw(i)
                difference.append((x[1].astype(np.float64)-x[0].astype(np.float64))[m.all(axis=0)])
            values = np.concatenate(difference)
            original = dict(data.normalization)
            self.assertAlmostEqual(original['seismic_difference_mean'], values.mean(), places=12)
            self.assertAlmostEqual(original['seismic_difference_std'], values.std(), places=12)
            self.assertEqual(original['seismic_difference_samples'], len(values))
            del data; gc.collect()
            path = root/'data/monitor/seismic.npy'
            seismic = np.load(path)
            xy = np.load(root/'data/monitor/xy.npy')
            seismic[np.isin(xy[:, 0], [50., 75.])] += 1e5  # canonical val/test wells 2,3
            np.save(path, seismic)
            other = PairedData(config)
            self.assertEqual(original, other.normalization)
            del other; gc.collect()

    def test_identical_surveys_use_positive_configured_floor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = make_example(root/'data')
            config['training']['difference_scale_floor_fraction'] = .02
            baseline = np.load(root/'data/baseline/seismic.npy')
            xy = np.load(root/'data/monitor/xy.npy')
            np.save(root/'data/monitor/seismic.npy', baseline[(xy[:, 0]/25).astype(int)])
            data = PairedData(config)
            norm = data.normalization
            self.assertEqual(norm['seismic_difference_std'], 0.)
            self.assertGreater(norm['seismic_difference_scale'], 0)
            self.assertAlmostEqual(norm['seismic_difference_scale'], .02*norm['seismic_std'])
            del data; gc.collect()


if __name__ == '__main__':
    unittest.main()
