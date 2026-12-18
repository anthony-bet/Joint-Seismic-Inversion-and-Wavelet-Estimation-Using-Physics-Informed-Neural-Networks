"""Actual offline W&B logging and diagnostics without held-out-label access."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from seismic_inversion.fourd.data import PairedData
from seismic_inversion.fourd.engine import train
from seismic_inversion.fourd.model import Inverse4D
from seismic_inversion.fourd.synthetic import make_example
from seismic_inversion.fourd.tracking import render_diagnostics, section_indices


class TrackingTests(unittest.TestCase):
    def test_fixed_section_and_no_test_labels(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = make_example(root/'data')
            data = PairedData(config)
            model = Inverse4D(data.samples, width=2)
            model.set_reference(torch.stack([data.item(i)['input'] for i in (0, 7)]))
            original = data.item
            def guarded(index, labels=False):
                if labels:
                    self.assertIn(index, data.splits['train'])
                return original(index, labels)
            model.train()
            rng = torch.get_rng_state().clone()
            with patch.object(data, 'item', side_effect=guarded):
                paths = render_diagnostics(model, data, root/'images', 1, max_traces=4)
            self.assertTrue(model.training)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(len(paths), 5)
            self.assertIn('time_shifts_x_twt', paths)
            self.assertTrue(all(p.stat().st_size > 1000 for p in paths.values()))
            from matplotlib.image import imread
            inversion = imread(paths['inversion_x_twt'])
            self.assertGreater(inversion.shape[1], inversion.shape[0])
            section = json.loads((root/'images/section.json').read_text())
            ids, y = section_indices(data.surveys[0].xy, 4)
            self.assertEqual(section['trace_indices'], ids.tolist())
            self.assertEqual(section['time_shift']['datum_ms'], 0.)
            statistics = json.loads((root/'images/shift_statistics.json').read_text())
            self.assertIn('cumulative_rms_ms', statistics)
            self.assertIn('interval_rms_ms', statistics)
            self.assertTrue(np.all(data.surveys[0].xy[ids, 1] == y))
            del original, guarded, data
            import gc
            gc.collect()

    def test_offline_training_logs_scalars_and_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = make_example(root/'data')
            config['training']['epochs'] = 1
            config['wandb'] = dict(enabled=True, mode='offline', project='4d-tracking-tests',
                                   image_every_epochs=1, section_max_traces=4)
            checkpoint = train(config, root/'training', 'cpu')
            self.assertTrue(checkpoint.exists())
            info = json.loads((root/'training/wandb_run.json').read_text())
            self.assertEqual(info['mode'], 'offline')
            self.assertTrue(list((root/'training/wandb').glob('offline-run-*/*.wandb')))
            self.assertEqual(len(list((root/'training/diagnostics').glob('*/*.png'))), 10)
            # Only one recorded epoch; final visualizations do not add optimizer steps.
            with (root/'training/metrics.csv').open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['steps'], '2')
            self.assertGreaterEqual(float(rows[0]['L7']), 0)
            self.assertIn('seismic_mae_difference', rows[0])
            self.assertIn('cosine_difference', rows[0])
            import wandb
            wandb.teardown()


if __name__ == '__main__':
    unittest.main()
