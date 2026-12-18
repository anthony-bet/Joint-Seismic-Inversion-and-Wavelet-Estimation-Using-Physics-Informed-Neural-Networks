"""Controlled kinematics and actual offscreen Qt interaction for the teaching app."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from seismic_inversion.time_shift_demo.core import Parameters, simulate, export_csv


class KinematicsTests(unittest.TestCase):
    def test_no_change_and_arbitrary_datum(self):
        p = replace(Parameters(), zone_a_percent=0., datum_ms=8.)
        m = simulate(p)
        np.testing.assert_array_equal(m.delta_shift_ms, 0)
        np.testing.assert_array_equal(m.shift_ms, 8)
        np.testing.assert_allclose(m.time_monitor_ms-m.time_base_ms, 8, atol=1e-12, rtol=0)

    def test_faster_zone_then_plateau_not_return_to_zero(self):
        m = simulate()
        p = m.parameters
        expected = p.zone_a_width_ms*(1/1.1-1)
        self.assertAlmostEqual(m.shift_ms[-1], expected, places=10)
        after = m.time_base_ms >= p.zone_a_top_ms+p.zone_a_width_ms
        np.testing.assert_allclose(m.shift_ms[after], expected, atol=1e-10, rtol=0)
        self.assertEqual(m.delta_shift_ms[-1], 0)
        self.assertLess(m.shift_ms[-1], 0)

    def test_opposite_zones_reverse_the_trend(self):
        m = simulate(replace(Parameters(), zone_b_percent=-10.))
        a = (m.time_base_ms[:-1] >= 1300) & (m.time_base_ms[:-1] < 1500)
        b = (m.time_base_ms[:-1] >= 1700) & (m.time_base_ms[:-1] < 1900)
        self.assertTrue((m.delta_shift_ms[a] < 0).all())
        self.assertTrue((m.delta_shift_ms[b] > 0).all())
        self.assertAlmostEqual(m.shift_ms[-1], 200*(1/1.1-1)+200*(1/.9-1), places=10)

    def test_sampling_changes_delta_but_not_event_shifts(self):
        a = simulate()
        b = simulate(replace(Parameters(), dt_ms=4.))
        np.testing.assert_allclose(a.shift_ms[::2], b.shift_ms, atol=1e-10, rtol=0)
        np.testing.assert_allclose(a.delta_shift_ms[::2]*2, b.delta_shift_ms, atol=1e-12, rtol=0)

    def test_fixed_depth_twt_and_tau_identity(self):
        m = simulate(replace(Parameters(), zone_a_percent=-20., zone_b_percent=15., datum_ms=-6.))
        dz = np.diff(m.depth_edges_m)
        np.testing.assert_allclose(2000*dz/m.vp_monitor, np.diff(m.time_monitor_ms), atol=1e-10, rtol=0)
        np.testing.assert_allclose(np.diff(m.shift_ms), m.delta_shift_ms, atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.log(m.vp_monitor/m.vp_base),
            -np.log1p(m.delta_shift_ms/m.parameters.dt_ms), atol=1e-12, rtol=0)

    def test_export_preserves_interval_and_event_relationships(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'synthetic.csv'
            m = simulate()
            export_csv(m, path)
            a = np.genfromtxt(path, delimiter=',', names=True)
            np.testing.assert_allclose(a['S_bottom_ms']-a['S_top_ms'], a['delta_shift_ms'], atol=1e-9, rtol=0)
            np.testing.assert_allclose(a['t_monitor_top_ms']-a['t_base_top_ms'], a['S_top_ms'], atol=1e-8, rtol=0)
            self.assertEqual(json.loads(path.with_suffix('.json').read_text())['parameters']['dt_ms'], 2.)
            with self.assertRaises(FileExistsError):
                export_csv(m, path)

    def test_invalid_parameters_are_rejected(self):
        for change in ({'dt_ms': 0}, {'dt_ms': 7}, {'vp_top': 0}, {'datum_ms': float('nan')},
                       {'zone_a_percent': -110}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                simulate(replace(Parameters(), **change))


class InterfaceTests(unittest.TestCase):
    def test_presets_selection_sampling_and_four_panels(self):
        from PyQt5 import QtGui, QtWidgets as Q
        from seismic_inversion.time_shift_demo.app import ShiftDemo
        application = Q.QApplication.instance() or Q.QApplication([])
        window = ShiftDemo()
        try:
            window.show()
            application.processEvents()
            self.assertLess(abs(QtGui.QFontMetrics(window.font()).boundingRect('Time shift').x()), 20)
            window.preset.setCurrentText('Duas zonas com sinais opostos')
            self.assertLess(window.model.delta_shift_ms.min(), 0)
            self.assertGreater(window.model.delta_shift_ms.max(), 0)
            window.k_spin.setValue(200)
            before = window.model.time_base_ms[window.index]
            window.dt.setCurrentIndex(window.dt.findData(4.))
            self.assertEqual(window.model.time_base_ms[window.index], before)
            self.assertEqual(window.k_slider.value(), window.index)
            window.redraw.stop()
            window.draw()
            window.canvas.draw()
            self.assertEqual(len(window.figure.axes), 4)
            self.assertIn('S[k+1]', window.inspector.text())
            window.preset.setCurrentText('Somente shift no topo (datum)')
            np.testing.assert_array_equal(window.model.delta_shift_ms, 0)
            np.testing.assert_array_equal(window.model.shift_ms, 8)
        finally:
            window.redraw.stop()
            window.close()
            application.processEvents()


if __name__ == '__main__':
    unittest.main()
