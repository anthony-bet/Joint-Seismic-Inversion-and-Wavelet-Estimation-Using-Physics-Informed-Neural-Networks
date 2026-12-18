"""Compare checked wells on common physical axes, including missing data."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import tempfile
import unittest
import numpy as np
import lasio
from PyQt5 import QtCore, QtWidgets as Q
from seismic_inversion.viewer.app import Viewer
import test_viewer as fixtures


class MultiwellTests(unittest.TestCase):
    def write_log(self, root, index, curve='IP2013', unit='test'):
        las = lasio.LASFile()
        las.well.WELL = f'W{index}'
        las.append_curve('DEPT', [100, 101, 102, 103, 104], unit='m')
        las.append_curve('Time', [0, 2, 4, 6, 8], unit='ms')
        las.append_curve(curve, np.arange(5) + index * 10, unit=unit)
        path = root / f'W{index}.las'
        las.write(str(path), version=2)
        return str(path)

    def test_checked_curves_band_and_invalid_wells(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            viewer = Viewer()
            try:
                viewer.loaded(fixtures.ViewerTests().fixture(root))
                viewer.temporal.setChecked(False)
                viewer.figure.set_size_inches(24, 8)
                viewer.add_well_paths([self.write_log(root, i) for i in range(3)] +
                                      [self.write_log(root, 3, curve='OTHER'), self.write_log(root, 4, unit='different')])
                viewer.curve.setCurrentText('IP2013')
                self.assertEqual(viewer.wells.item(0, 0).checkState(), QtCore.Qt.Checked)
                for row in range(1, 5):
                    viewer.wells.item(row, 0).setCheckState(QtCore.Qt.Checked)
                viewer.time_band.setValue((1, 3))
                viewer._draw()
                self.assertEqual([axis.get_title() for axis in viewer.log_axes], ['W0', 'W1', 'W2', 'W3', 'W4'])
                curves = [line for axis in viewer.log_axes for line in axis.lines if not line.get_label().startswith('_')]
                self.assertEqual([line.get_label() for line in curves], ['W0', 'W1', 'W2', 'W4'])
                self.assertEqual(viewer.log_ax.get_ylim(), (6, 2))
                for axis in viewer.log_axes:
                    self.assertTrue(axis.get_shared_y_axes().joined(axis, viewer.log_ax))
                viewer.log_ax.set_ylim(5, 3)
                self.assertTrue(all(axis.get_ylim() == (5, 3) for axis in viewer.log_axes))
                np.testing.assert_array_equal(curves[1].get_xdata()[1:4], [11, 12, 13])
                self.assertTrue(np.isnan(curves[1].get_xdata()[[0, 4]]).all())
                self.assertEqual(len(viewer.well_plot_errors), 1)
                self.assertIn('W3', viewer.well_plot_errors[0])
                viewer.wells.selectRow(1)
                viewer.wells.item(1, 0).setCheckState(QtCore.Qt.Unchecked)
                viewer._draw()
                self.assertEqual([axis.get_title() for axis in viewer.log_axes], ['W0', 'W2', 'W3', 'W4'])
                self.assertFalse(viewer.console_namespace()['wells'][1]['visible'])
                self.assertTrue(all(viewer.wells.cellWidget(row, 3).currentText() == 'train' for row in range(5)))
                for row in range(5):
                    viewer.wells.item(row, 0).setCheckState(QtCore.Qt.Unchecked)
                viewer._draw()
                self.assertFalse(viewer.log_ax.lines)
                self.assertIn('Marque os poços', viewer.log_ax.texts[0].get_text())
                viewer.canvas.draw()
            finally:
                viewer.timer.stop(); viewer.close()

    def test_twenty_wells_remain_visible_after_resize(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            viewer = Viewer()
            try:
                viewer.loaded(fixtures.ViewerTests().fixture(root))
                viewer.temporal.setChecked(False)
                viewer.add_well_paths([self.write_log(root, i) for i in range(20)])
                for row in range(20):
                    viewer.wells.item(row, 0).setCheckState(QtCore.Qt.Checked)
                for width in (800, 1200):
                    viewer.figure.set_size_inches(width / 100, 7)
                    viewer._draw(); viewer.canvas.draw()
                    self.assertEqual(len(viewer.log_axes), 20)
                    self.assertEqual([axis.get_title() for axis in viewer.log_axes], [f'W{i}' for i in range(20)])
                    self.assertEqual(viewer.log_axes[0].get_title(), 'W0')
                    self.assertLessEqual(viewer.log_ax.get_xlim()[0], 0)
                    self.assertLess(viewer.log_ax.get_xlim()[1], 10)
                    self.assertEqual(viewer.log_axes[-1].get_title(), 'W19')
                    self.assertGreaterEqual(viewer.log_axes[-1].get_xlim()[1], 194)
                    self.assertTrue(all(axis.get_ylim() == (8, 0) for axis in viewer.log_axes))
                    panel = viewer.well_frame.get_position()
                    for axis in viewer.log_axes:
                        self.assertGreaterEqual(axis.get_position().x0, panel.x0 - 1e-6)
                        self.assertLessEqual(axis.get_position().x1, panel.x1 + 1e-6)
                        self.assertAlmostEqual(axis.get_position().height, panel.height)
                        self.assertEqual(axis.title.get_rotation(), 0)
                        self.assertEqual(axis.get_xlabel(), '')
                    self.assertEqual(viewer.well_frame.get_xlabel(), '')
            finally:
                viewer.timer.stop(); viewer.close()


if __name__ == '__main__':
    unittest.main()
