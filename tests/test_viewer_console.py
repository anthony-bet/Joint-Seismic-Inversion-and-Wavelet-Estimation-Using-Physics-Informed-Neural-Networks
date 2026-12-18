"""Console commands inspect source data and follow the confirmed UI selection."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PyQt5 import QtCore, QtWidgets as Q
from PyQt5.QtTest import QTest
from seismic_inversion.viewer.app import Viewer
from seismic_inversion.viewer.console import LazyCube, PythonConsole
import test_viewer as fixtures


class ConsoleTests(unittest.TestCase):
    def test_lazy_source_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            survey = fixtures.ViewerTests().fixture(Path(temporary))
            with patch.object(survey, 'traces', wraps=survey.traces) as read:
                cube = LazyCube(survey)
                self.assertEqual(cube.shape, (6, 5))
                self.assertEqual(read.call_count, 0)
                np.testing.assert_array_equal(cube[3, 1:4], [31, 32, 33])
                read.assert_called_once_with([3])
                values = cube[3]
                values[:] = -999
                np.testing.assert_array_equal(cube[3], [30, 31, 32, 33, 34])
                self.assertEqual(cube[[], :].shape, (0, 5))
                np.testing.assert_array_equal(cube[-1, :2], [50, 51])

    def test_python_execution_help_and_recovery(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        console = PythonConsole(lambda: {'np': np})
        console.input.setPlainText('/help')
        QTest.keyClick(console.input, QtCore.Qt.Key_Return)
        self.assertIn('trace(i=None', console.output.toPlainText())
        console.execute('a = np.arange(3)')
        console.execute('a * 2')
        np.testing.assert_array_equal(console.namespace['_'], [0, 2, 4])
        console.execute('for i in range(2):')
        console.execute('    print(i)')
        self.assertIn('0\n1', console.output.toPlainText())
        console.execute('/vars')
        self.assertIn('a: ndarray shape=(3,)', console.output.toPlainText())
        console.execute('print("before error"); 1 / 0')
        self.assertIn('before error', console.output.toPlainText())
        self.assertIn('ZeroDivisionError', console.output.toPlainText())
        console.execute('exit()')
        self.assertIn('SystemExit', console.output.toPlainText())
        console.execute('a.sum()')
        self.assertEqual(console.namespace['_'], 3)
        console.close()

    def test_live_selection_and_reload(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            survey = fixtures.ViewerTests().fixture(Path(temporary))
            viewer = Viewer()
            try:
                console = viewer.console
                console.execute('trace()')
                self.assertIn('Abra um cubo primeiro', console.output.toPlainText())
                viewer.loaded(survey)
                console.execute('saved = cube[3].copy()')
                viewer.time_band.setValue((1, 3))
                console.execute('trace(3, band=True)')
                np.testing.assert_array_equal(console.namespace['_'], [31, 32, 33])
                console.execute('np.column_stack((band_time_ms, trace(3, band=True)))')
                np.testing.assert_array_equal(console.namespace['_'], [[2, 31], [4, 32], [6, 33]])
                console.execute('zone_mask(3)')
                np.testing.assert_array_equal(console.namespace['_'], [False, True, True, True, False])
                viewer.sliders['x'].setValue(0); viewer.sliders['y'].setValue(0)
                console.execute('trace_index')
                self.assertEqual(console.namespace['_'], 3)
                console.execute('xy[0, 0] = -1')
                self.assertIn('read-only', console.output.toPlainText())
                np.testing.assert_array_equal(survey.xy[0], [125, 225])
                viewer.loaded(survey)
                console.execute('band_time_ms')
                np.testing.assert_array_equal(console.namespace['_'], [0, 2, 4, 6, 8])
                np.testing.assert_array_equal(console.namespace['saved'], [30, 31, 32, 33, 34])
                viewer.canvas.draw()
            finally:
                viewer.timer.stop(); viewer.close()


if __name__ == '__main__':
    unittest.main()
