"""Zone preview is visual only; export preserves the complete selected window."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import segyio
from PyQt5 import QtCore, QtWidgets as Q
from PyQt5.QtTest import QTest
from seismic_inversion.viewer.app import Viewer
from seismic_inversion.viewer.core import export_bundle
import test_viewer as fixtures
import test_viewer_pair as pair_fixtures


class PreviewTests(unittest.TestCase):
    def test_ui_exports_original_band_and_zone_mask_with_either_preview_state(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Include samples outside the horizons, use different survey amplitudes
            # and shuffled monitor headers, and exercise the actual GUI export path.
            pair, _ = pair_fixtures.PairTests().fixture(root)
            for paired in (False,True):
                viewer = Viewer()
                try:
                    viewer.loaded(pair if paired else pair.baseline)
                    self.assertFalse(viewer.temporal.isChecked())
                    viewer.time_band.setValue((1,4)) # 2..8 ms; ROI ends at 6 ms.
                    viewer.segy.setChecked(True)
                    for preview in (False,True):
                        viewer.temporal.setChecked(preview)
                        viewer._draw()
                        destination=root/f'export_{paired}_{preview}'
                        destination.mkdir()
                        operations=[]
                        viewer.start=lambda operation,callback:operations.append(operation)
                        with patch.object(Q.QFileDialog,'getExistingDirectory',return_value=str(destination)):
                            viewer.export()
                        metadata=operations[0](lambda current,total:None)
                        output=next(destination.iterdir())
                        time=np.load(output/'time_ms.npy')
                        np.testing.assert_array_equal(time,[2,4,6,8])
                        self.assertFalse(metadata['temporal_filter'])
                        mask=np.load(output/'seismic_mask.npy')[:,0]
                        np.testing.assert_array_equal(mask,np.tile([True,True,True,False],(len(mask),1)))
                        source_ids=np.load(output/'source_trace_indices.npy')
                        for role in (('baseline','monitor') if paired else ('single',)):
                            stem=f'seismic_{role}' if paired else 'seismic'
                            c=0 if role!='monitor' else 1
                            source=pair.baseline if c==0 else pair.monitor
                            ids=source_ids[:,c] if paired else source_ids
                            expected=source.traces(ids)[:,1:5]
                            actual=np.load(output/f'{stem}.npy')[:,0]
                            np.testing.assert_array_equal(actual,expected)
                            self.assertTrue((actual[~mask]!=0).all())
                            with segyio.open(str(output/f'{stem}.sgy'),ignore_geometry=True) as stream:
                                np.testing.assert_array_equal(stream.samples,time)
                                np.testing.assert_array_equal(stream.trace.raw[:],expected)
                finally:
                    viewer.timer.stop();viewer.close()

    def test_temporal_checkbox_alone_changes_display_and_restores_original(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            survey = fixtures.ViewerTests().fixture(Path(temporary))
            survey.top[0] = 4
            viewer = Viewer()
            try:
                viewer.loaded(survey)
                viewer.temporal.setChecked(False)
                viewer.sliders['time'].setValue(1)  # 2 ms: before top for trace 0.
                viewer._draw()
                self.assertEqual(viewer.section_axes[0].get_ylim(), (8, 0))
                raw = np.asarray(viewer.map_ax.collections[0].get_array()).copy()
                self.assertEqual(raw[0], 1)
                QTest.mouseClick(viewer.temporal, QtCore.Qt.LeftButton)
                self.assertTrue(viewer.temporal.isChecked())
                self.assertTrue(viewer.timer.isActive())
                viewer._draw()
                self.assertEqual(viewer.section_axes[0].get_ylim(), (8, 0))
                self.assertEqual(viewer.sliders['time'].minimum(), 0)
                self.assertEqual(viewer.map_ax.collections[0].get_array()[0], 0)
                # X=125 section has trace 4 followed by trace 0: the latter's
                # first plotted sample must be zero, not its original amplitude.
                mesh = viewer.section_axes[0].collections[0].get_array()
                self.assertEqual(mesh[0, 1], 0)
                QTest.mouseClick(viewer.temporal, QtCore.Qt.LeftButton)
                viewer._draw()
                self.assertEqual(viewer.section_axes[0].get_ylim(), (8, 0))
                np.testing.assert_array_equal(viewer.map_ax.collections[0].get_array(), raw)
            finally:
                viewer.timer.stop(); viewer.close()

    def test_zone_preview_preserves_export_window_and_raw_samples(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            survey = fixtures.ViewerTests().fixture(root)
            survey.top[0] = 4  # Valid trace whose sample at 2 ms must be zeroed.
            original = survey.traces(np.arange(survey.n))
            viewer = Viewer()
            try:
                viewer.loaded(survey)
                for spatial in (False, True):
                    for temporal in (False, True):
                        viewer.spatial.setChecked(spatial)
                        viewer.temporal.setChecked(temporal)
                        viewer.sliders['time'].setValue(1)
                        viewer._draw()
                        out = root / f'{spatial}_{temporal}'
                        export_bundle(survey, out, spatial=spatial, temporal=False, time_range_ms=(0, 8))
                        ids = np.load(out / 'source_trace_indices.npy')
                        time = np.load(out / 'time_ms.npy')
                        seismic = np.load(out / 'seismic.npy')
                        mask = np.load(out / 'seismic_mask.npy')
                        np.testing.assert_array_equal(seismic[:, 0], original[ids])
                        artist = viewer.map_ax.collections[0]
                        np.testing.assert_array_equal(artist.get_offsets(), survey.xy[ids])
                        index = int(np.flatnonzero(time == survey.time[viewer.sliders['time'].value()])[0])
                        expected = np.where(mask[:, 0, index], seismic[:, 0, index], 0) if temporal else seismic[:, 0, index]
                        np.testing.assert_array_equal(artist.get_array(), expected)
                        for axis in (*viewer.section_axes, viewer.log_ax):
                            self.assertEqual(axis.get_ylim(), (time[-1], time[0]))
                        self.assertEqual(viewer.sliders['time'].minimum(), 0)
                        viewer.canvas.draw()
                viewer.temporal.setChecked(False)
                viewer.spatial.setChecked(False)
                viewer._draw()
                np.testing.assert_array_equal(viewer.map_ax.collections[0].get_offsets(), survey.xy)
                np.testing.assert_array_equal(viewer.map_ax.collections[0].get_array(), original[:, viewer.sliders['time'].value()])
                np.testing.assert_array_equal(survey.traces(np.arange(survey.n)), original)
                survey.covered[:] = False
                viewer.spatial.setChecked(True)
                viewer._draw()
                self.assertIn('Prévia vazia', viewer.preview_info.text())
            finally:
                viewer.timer.stop(); viewer.close()

    def test_xy_checkbox_filters_display_without_temporal_preview(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as temporary:
            survey = fixtures.ViewerTests().fixture(Path(temporary))
            viewer = Viewer()
            try:
                viewer.loaded(survey)
                # XY remains independent of temporal cropping.
                viewer.temporal.setChecked(False)
                for spatial in (False, True, False, True):
                    viewer.spatial.setChecked(spatial)
                    viewer._draw()
                    ids = np.flatnonzero(survey.covered) if spatial else np.arange(survey.n)
                    artist = viewer.map_ax.collections[0]
                    np.testing.assert_array_equal(artist.get_offsets(), survey.xy[ids])
                    np.testing.assert_array_equal(artist.get_array(), survey.traces(ids)[:, viewer.sliders['time'].value()])
                    self.assertEqual(viewer.section_axes[0].get_ylim(), (8, 0))
                    self.assertFalse(viewer.temporal.isChecked())
                    viewer.canvas.draw()
            finally:
                viewer.timer.stop(); viewer.close()


if __name__ == '__main__':
    unittest.main()
