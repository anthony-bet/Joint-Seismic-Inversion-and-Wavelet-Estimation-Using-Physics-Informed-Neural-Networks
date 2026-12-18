"""Resolve paired or historical data paths without starting an experiment."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import yaml
from seismic_inversion.fourd.__main__ import main


class ConfigPathTests(unittest.TestCase):
    def test_export_completed_predictions(self):
        with patch.object(sys, 'argv', ['fourd', 'export-segy', '--prediction', 'prediction', '--output', 'segy']), \
             patch('seismic_inversion.fourd.segy_export.export_prediction_segy') as export:
            main()
        export.assert_called_once_with('prediction', 'segy')

    def test_pair_and_legacy_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            config_path = Path(temporary)/'config.yaml'
            for paths in ({'pair': 'paired_export'}, {'baseline': 'base_export', 'monitor': 'monitor_export'}):
                with self.subTest(paths=paths):
                    config_path.write_text(yaml.safe_dump({'data': paths}), encoding='utf-8')
                    with patch.object(sys, 'argv', ['fourd', 'train', '--config', str(config_path),
                                                   '--output', 'unused', '--device', 'cuda']), \
                         patch('seismic_inversion.fourd.__main__.train') as train:
                        main()
                    resolved = train.call_args.args[0]['data']
                    self.assertEqual(resolved, {k: str(Path(v).resolve()) for k, v in paths.items()})
