"""Nyquist prefilter checks with known spectra, null gaps and irregular times."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import lasio
from PyQt5 import QtWidgets as Q
from seismic_inversion.viewer.core import resample_log
import test_viewer_resampling as ui_fixture


class LowpassTests(unittest.TestCase):
    def test_attenuates_alias_and_preserves_low_frequency_and_phase(self):
        time = np.arange(0, 2000, .25)
        target = np.arange(0, 2000, 2)
        values = np.sin(2 * np.pi * 50 * time / 1000) + .8 * np.sin(2 * np.pi * 800 * time / 1000)
        raw = resample_log(time, values, target)
        filtered, info = resample_log(time, values, target, antialias=True, return_info=True)
        middle = (target > 200) & (target < 1800)
        reference = np.sin(2 * np.pi * 50 * target[middle] / 1000)
        self.assertGreater(np.sqrt(np.mean((raw[middle] - reference) ** 2)), .5)
        self.assertLess(np.sqrt(np.mean((filtered[middle] - reference) ** 2)), .01)
        # No measurable lag or inversion at the retained low frequency.
        self.assertGreater(np.corrcoef(filtered[middle], reference)[0, 1], .9999)
        self.assertEqual(info['cutoff_hz'], 250)
        self.assertEqual(info['filtered_segments'], 1)

    def test_irregular_time_preserves_dc_and_does_not_cross_null_gaps(self):
        time = np.cumsum(.2 + .04 * np.sin(np.arange(10000)))
        target = np.arange(2, 1998, 2)
        values = np.where(time < 1000, 5., 100.)
        values[(time >= 900) & (time <= 1100)] = np.nan
        filtered, info = resample_log(time, values, target, antialias=True, return_info=True)
        self.assertTrue(np.isnan(filtered[(target >= 900) & (target <= 1100)]).all())
        np.testing.assert_allclose(filtered[target < 899], 5, atol=1e-5)
        np.testing.assert_allclose(filtered[target > 1101], 100, atol=1e-5)
        self.assertEqual(info['regularized_segments'], 2)
        self.assertEqual(info['filtered_segments'], 2)

    def test_short_segments_and_no_downsampling(self):
        with self.assertRaisesRegex(ValueError, 'curto'):
            resample_log(np.arange(10) * .1, np.ones(10), [.4], antialias=True, target_dt_ms=2)
        values = np.arange(10, dtype=float)
        output, info = resample_log(np.arange(10) * 2, values, np.arange(19), antialias=True, return_info=True)
        np.testing.assert_allclose(output, np.arange(19) / 2)
        self.assertEqual(info['filtered_segments'], 0)
        self.assertEqual(info['no_downsampling_segments'], 1)

    def test_ui_option_matches_export_and_remains_opt_in(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            viewer, paths = ui_fixture.ResamplingTests().make_viewer(root)
            try:
                # Replace the tiny UI fixture with dense logs long enough to filter.
                for path in paths:
                    time = np.arange(65) / 16
                    las = lasio.LASFile()
                    las.append_curve('DEPT', np.arange(65) + 100, unit='m')
                    las.append_curve('Time', time, unit='ms')
                    las.append_curve('IP', 6000 + 200 * np.sin(2 * np.pi * 1200 * time * 2 / 1000), unit='test')
                    las.write(path, version=2)
                self.assertFalse(viewer.antialias.isChecked())
                self.assertFalse(viewer.antialias.isEnabled())
                viewer.resample_enabled.setChecked(True)
                unfiltered = viewer._resampled_logs[paths[0]][1].copy()
                viewer.antialias.setChecked(True)
                self.assertTrue(viewer.antialias.isEnabled())
                self.assertIn('250 Hz', viewer.lowpass_info.text())
                filtered = viewer._resampled_logs[paths[0]][1].copy()
                self.assertGreater(np.max(abs(filtered - unfiltered)), 1)
                output, metadata = ui_fixture.ResamplingTests().export(viewer, root)
                label_mask = np.load(output / 'labeled_mask.npy')[0, 0]
                np.testing.assert_array_equal(np.load(output / 'labeled_impedance.npy')[0, 0], np.where(label_mask, filtered, 0))
                self.assertTrue(metadata['resampling']['antialias'])
                self.assertEqual(metadata['resampling']['cutoff_hz'], 250)
                self.assertEqual(metadata['wells'][0]['lowpass']['filtered_segments'], 1)
                viewer.temporal.setChecked(False)
                self.assertTrue(viewer.antialias.isChecked())
                self.assertTrue(viewer.resampling_current())
                viewer.antialias.setChecked(False)
                viewer.temporal.setChecked(True)
                np.testing.assert_array_equal(viewer._resampled_logs[paths[0]][1], unfiltered)
                viewer.resample_enabled.setChecked(False)
                with patch('seismic_inversion.viewer.app.resample_log', side_effect=AssertionError('implicit filtering')), patch('seismic_inversion.viewer.core.resample_log', side_effect=AssertionError('implicit filtering')):
                    viewer.antialias.setChecked(True)
                    self.assertFalse(viewer.antialias.isEnabled())
                    _, metadata = ui_fixture.ResamplingTests().export(viewer, root)
                    self.assertFalse(metadata['resampling']['antialias'])
            finally:
                viewer.timer.stop(); viewer.close()


if __name__ == '__main__':
    unittest.main()
