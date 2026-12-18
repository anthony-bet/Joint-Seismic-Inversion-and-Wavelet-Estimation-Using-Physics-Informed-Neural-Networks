"""Time controls, plot bounds and export wiring on a tiny survey."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets as Q
from PyQt5.QtTest import QTest
from seismic_inversion.viewer.app import Viewer
import test_viewer as fixtures


class TimeBandUITests(unittest.TestCase):
    def test_controls_plots_and_export_share_time_band(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            survey = fixtures.ViewerTests().fixture(root)
            viewer = Viewer()
            try:
                viewer.loaded(survey)
                viewer.temporal.setChecked(False)
                self.assertEqual(viewer.time_band.value(), (0, 4))
                viewer.sliders['time'].setValue(4)
                viewer.time_band.setValue((1, 3))
                self.assertEqual(viewer.time_min.value(), 2)
                self.assertEqual(viewer.time_max.value(), 6)
                self.assertEqual(viewer.sliders['time'].minimum(), 1)
                self.assertEqual(viewer.sliders['time'].maximum(), 3)
                self.assertEqual(viewer.sliders['time'].value(), 3)
                viewer._draw()
                for axis in (*viewer.section_axes, viewer.log_ax):
                    self.assertEqual(axis.get_ylim(), (6, 2))
                self.assertIn('6 ms', viewer.map_ax.get_title())
                # Check that only selected samples feed the section/contrast.
                self.assertEqual(viewer.figure.axes[1].collections[0].get_array().shape[0], 3)
                viewer.temporal.setChecked(False)
                operations = []
                viewer.start = lambda operation, callback: operations.append(operation)
                with patch.object(Q.QFileDialog, 'getExistingDirectory', return_value=str(root)):
                    viewer.export()
                metadata = operations[0](lambda current, total: None)
                self.assertEqual(metadata['exported_time_range_ms'], [2, 6])
                output = next(root.glob('viewer_*'))
                np.testing.assert_array_equal(np.load(output / 'time_ms.npy'), [2, 4, 6])
                # Typing (and losing focus) must not update the band or plots.
                viewer.timer.stop()
                viewer.time_min.lineEdit().selectAll()
                QTest.keyClicks(viewer.time_min.lineEdit(), '4.1')
                self.assertEqual(viewer.time_band.value(), (1, 3))
                self.assertFalse(viewer.timer.isActive())
                Q.QApplication.sendEvent(viewer.time_min, QtGui.QFocusEvent(QtCore.QEvent.FocusOut))
                self.assertEqual(viewer.time_band.value(), (1, 3))
                self.assertFalse(viewer.timer.isActive())
                # Enter commits, snaps to samples, and schedules a redraw.
                QTest.keyClick(viewer.time_min, QtCore.Qt.Key_Return)
                self.assertEqual(viewer.time_band.value(), (2, 3))
                self.assertEqual(viewer.time_min.value(), 4)
                self.assertTrue(viewer.timer.isActive())
                viewer.timer.stop()
                viewer.time_max.lineEdit().selectAll()
                QTest.keyClicks(viewer.time_max.lineEdit(), '8')
                self.assertEqual(viewer.time_band.value(), (2, 3))
                self.assertFalse(viewer.timer.isActive())
                QTest.keyClick(viewer.time_max.lineEdit(), QtCore.Qt.Key_Enter)
                self.assertEqual(viewer.time_band.value(), (2, 4))
                viewer.time_band.setValue((4, 4))
                self.assertEqual(viewer.time_band.value(), (3, 4))
                viewer.loaded(survey)
                self.assertEqual(viewer.time_band.value(), (0, 4))
            finally:
                viewer.timer.stop()
                viewer.close()


if __name__ == '__main__':
    unittest.main()
