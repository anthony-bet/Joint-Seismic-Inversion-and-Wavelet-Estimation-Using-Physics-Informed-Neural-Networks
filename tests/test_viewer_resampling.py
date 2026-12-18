"""Resampling is opt-in, persistent, and consistent with both export formats."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import lasio
from PyQt5 import QtWidgets as Q
from seismic_inversion.viewer.app import Viewer
from seismic_inversion.viewer.core import resample_log
from seismic_inversion.viewer.dataset import PreparedBundle
import test_viewer as fixtures


class ResamplingTests(unittest.TestCase):
    def make_viewer(self, root):
        survey = fixtures.ViewerTests().fixture(root)
        paths = []
        for i in range(3):
            las = lasio.LASFile()
            las.append_curve('DEPT', np.arange(9) + 100, unit='m')
            las.append_curve('Time', np.arange(9) / 2, unit='ms')
            las.append_curve('IP', np.arange(9) * 5, unit='test')
            path = root / f'W{i}.las'
            las.write(str(path), version=2)
            paths.append(str(path))
        viewer = Viewer()
        viewer.loaded(survey); viewer.add_well_paths(paths)
        viewer.curve.setCurrentText('IP'); viewer.scale.setValue(2)
        for row, trace in enumerate([0, 1, 3]):
            for col, value in enumerate(survey.xy[trace], 1):
                viewer.wells.item(row, col).setText(str(value))
            viewer.wells.cellWidget(row, 3).setCurrentText(['train', 'val', 'test'][row])
        viewer.training.setChecked(True)
        return viewer, paths

    def export(self, viewer, root):
        operations = []
        viewer.start = lambda operation, callback: operations.append(operation)
        with patch.object(Q.QFileDialog, 'getExistingDirectory', return_value=str(root)):
            viewer.export()
        metadata = operations[0](lambda current, total: None)
        return max(root.glob('viewer_*'), key=lambda path: path.name), metadata

    def test_unchecked_never_interpolates_and_preserves_native_sampling(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # No automatic interpolation is allowed, including during export.
            with patch('seismic_inversion.viewer.app.resample_log', side_effect=AssertionError('implicit interpolation')), patch('seismic_inversion.viewer.core.resample_log', side_effect=AssertionError('implicit interpolation')):
                viewer, paths = self.make_viewer(root)
                try:
                    self.assertFalse(viewer.resample_enabled.isChecked())
                    self.assertTrue(viewer.export_button.isEnabled())
                    for crop in (False, True):
                        viewer.temporal.setChecked(crop)
                        viewer._draw()
                        self.assertEqual(len(viewer.log_ax.lines[0].get_ydata()), 9)
                    output, metadata = self.export(viewer, root)
                    self.assertEqual(metadata['well_sampling'], 'native')
                    self.assertFalse(metadata['resampling']['enabled'])
                    with np.load(output / metadata['wells'][0]['native_file']) as log:
                        np.testing.assert_array_equal(log['time_ms'], np.arange(9))
                        np.testing.assert_array_equal(log['values'], [0, 0, 10, 15, 20, 25, 30, 0, 0])
                    self.assertFalse((output / 'labeled_impedance.npy').exists())
                    with self.assertRaisesRegex(ValueError, 'amostragem original'):
                        PreparedBundle(output)
                finally:
                    viewer.timer.stop(); viewer.close()

    def test_checked_persists_across_crop_preview_and_transform_changes(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            viewer, paths = self.make_viewer(root)
            try:
                viewer.resample_enabled.setChecked(True)
                for map_mode in (0, 1):
                    viewer.map_mode.setCurrentIndex(map_mode)
                    for crop in (False, True, False):
                        viewer.temporal.setChecked(crop)
                        viewer._draw()
                        self.assertTrue(viewer.resample_enabled.isChecked())
                        self.assertTrue(viewer.resampling_current())
                        self.assertTrue(viewer.export_button.isEnabled())
                        time = np.array([0, 2, 4, 6, 8])
                        np.testing.assert_array_equal(viewer._resampled_logs[paths[0]][0], time)
                        np.testing.assert_array_equal(viewer._resampled_logs[paths[0]][1], time * 5)
                        np.testing.assert_array_equal(viewer.log_ax.lines[0].get_ydata(), time)
                        output, metadata = self.export(viewer, root)
                        self.assertTrue(metadata['resampling']['enabled'])
                        np.testing.assert_array_equal(np.load(output / 'time_ms.npy'), time)
                        mask = (time >= 2) & (time <= 6)
                        np.testing.assert_array_equal(np.load(output / 'labeled_impedance.npy')[0, 0], np.where(mask, time * 5, 0))
                        viewer.canvas.draw()
                viewer.value_scale.setValue(2)
                np.testing.assert_array_equal(viewer._resampled_logs[paths[0]][1], viewer._resampled_logs[paths[0]][0] * 10)
                viewer.resample_enabled.setChecked(False)
                with patch('seismic_inversion.viewer.app.resample_log', side_effect=AssertionError('unchecked interpolation')):
                    viewer.temporal.setChecked(True)
                    viewer._draw()
                    self.assertFalse(viewer.resampling_current())
                    self.assertEqual(len(viewer.log_ax.lines[0].get_ydata()), 9)
                viewer.resample_enabled.setChecked(True)
                self.assertTrue(viewer.resampling_current())
                np.testing.assert_array_equal(viewer._resampled_logs[paths[0]][0], [0, 2, 4, 6, 8])
            finally:
                viewer.timer.stop(); viewer.close()


if __name__ == '__main__':
    unittest.main()
