"""Closed-form balancing, conservation, deterministic state and training isolation."""
import csv
import gc
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from seismic_inversion.fourd.balancing import LossBalancer
from seismic_inversion.fourd.engine import train, evaluate
from seismic_inversion.fourd.synthetic import make_example
from seismic_inversion.fourd.losses import total_loss


class BalancingTests(unittest.TestCase):
    def test_closed_form_dwa_and_relobralo(self):
        for method, temperature, blend in (('dwa', 2., 1.), ('relobralo', .5, .1)):
            b = LossBalancer([1., 1.], dict(method=method, warmup_steps=1, update_every=1,
                temperature=temperature, alpha=.9, lookback_probability=1., min_factor=.1, max_factor=10.))
            b.observe([1., 1.])
            np.testing.assert_array_equal(b.weights, [1., 1.])
            b.observe([1., .5])
            exponential = np.exp(np.array([1., .5])/temperature)
            expected = (1-blend)*np.ones(2)+blend*2*exponential/exponential.sum()
            np.testing.assert_allclose(b.weights, expected, rtol=0, atol=1e-12)
            self.assertGreater(b.weights[0], b.weights[1])

    def test_bounds_budget_disabled_terms_and_zero_losses(self):
        prior = np.array([1., 1., .01, 0.])
        generator = np.random.default_rng(44)
        for method in ('dwa', 'relobralo'):
            b = LossBalancer(prior, dict(method=method, warmup_steps=1, update_every=1))
            for i in range(250):
                losses = generator.lognormal(0., 5., 4)
                if i % 5 == 0:
                    losses[2] = 0.
                b.observe(losses)
                self.assertTrue(np.isfinite(b.weights).all())
                self.assertAlmostEqual(b.weights.sum(), prior.sum(), places=11)
                self.assertTrue((b.weights >= prior*.25-1e-12).all())
                self.assertTrue((b.weights <= prior*4+1e-12).all())
                self.assertEqual(b.weights[3], 0.)

    def test_scale_invariance_and_missing_labels_not_treated_as_solved(self):
        options = dict(method='relobralo', warmup_steps=2, update_every=2)
        a, b = LossBalancer([1.,1.,.01], options), LossBalancer([1.,1.,.01], options)
        scales = np.array([1000., .001, .00001])
        for values in ([2, 4, 1], [1, 3, 1], [.5, 3, 1], [.4, 2, .9], [.3, 2, .9], [.2, 2, .9]):
            a.observe(values); b.observe(np.array(values)*scales)
        np.testing.assert_allclose(a.weights, b.weights, atol=1e-12, rtol=0)
        old = a.state_dict()
        a.observe([100., 0., 1.], available=[True, False, True])
        self.assertEqual(a.observations, old['observations'])
        self.assertEqual(a.skipped, old['skipped']+1)
        np.testing.assert_array_equal(a.weights, old['next_weights'])

    def test_state_roundtrip_reproduces_random_lookback(self):
        options = dict(method='relobralo', warmup_steps=2, update_every=2, lookback_probability=.5)
        a = LossBalancer([1., 1., .01], options, seed=31)
        for i in range(13):
            a.observe([1/(1+i), 1., .2])
        b = LossBalancer([1., 1., .01], options, seed=999)
        b.load_state_dict(json.loads(json.dumps(a.state_dict())))
        for i in range(13, 50):
            values = [1/(1+i), 1+i*.01, .2]
            a.observe(values); b.observe(values)
            np.testing.assert_array_equal(a.weights, b.weights)
        self.assertEqual(a.state_dict(), b.state_dict())

    def test_fixed_default_and_model_gradient(self):
        fixed = LossBalancer([1., 2., .01])
        fixed.observe([0., 100., .01])
        np.testing.assert_array_equal(fixed.weights, [1., 2., .01])
        b = LossBalancer([1.]*8, dict(method='dwa', warmup_steps=1, update_every=1))
        b.observe([1.]*8); b.observe([1., .1, .2, .3, .4, .5, .6, .7])
        parameter = torch.arange(1., 9., requires_grad=True)
        total_loss({f'L{i+1}': p.square() for i,p in enumerate(parameter)}, b.weights.tolist()).backward()
        torch.testing.assert_close(parameter.grad, 2*parameter.detach()*torch.tensor(b.weights, dtype=parameter.dtype))

    def test_invalid_options_and_losses(self):
        for options in ({'method':'gradnorm'}, {'temperature':0}, {'alpha':1}, {'min_factor':2},
                        {'update_every':0}, {'warmup_steps':-1}, {'typo':1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                LossBalancer([1.,1.], options)
        b = LossBalancer([1.,1.], {'method':'dwa'})
        for loss in ([np.nan,1], [-1,1], [1]):
            with self.assertRaises(ValueError):
                b.observe(loss)

    def test_training_logs_real_contributions_and_keeps_validation_fixed(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = make_example(root/'data')
            config['training']['weights'].append(1.)
            config['training'].update(loss_balancing=dict(method='relobralo', warmup_steps=0,
                update_every=1, lookback_probability=.5), evaluate_test_after_training=False)
            base = list(config['training']['weights'])
            with patch('seismic_inversion.fourd.engine.evaluate', wraps=evaluate) as validation:
                checkpoint = train(config, root/'training', 'cpu')
            for call in validation.call_args_list:
                self.assertEqual(call.args[6], base)
            # Mock call history retains datasets and their Windows memory maps.
            del call, validation
            with (root/'training/metrics.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                self.assertAlmostEqual(sum(float(row[f'lambda_L{i+1}']) for i in range(8)), sum(base), places=10)
                self.assertAlmostEqual(sum(float(row[f'weighted_L{i+1}']) for i in range(8)), float(row['loss']), places=5)
                expected = sum(base[i]*float(row[f'L{i+1}']) for i in range(8))
                self.assertAlmostEqual(expected, float(row['loss_fixed']), places=10)
            selected = json.loads((root/'training/selected_weights.json').read_text())
            self.assertFalse(selected['validation_uses_adaptive_weights'])
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            self.assertEqual(saved['config']['training']['weights'], base)
            self.assertGreater(saved['loss_balancing_state']['steps'], 0)
            gc.collect()


if __name__ == '__main__':
    unittest.main()
