"""Paired SEG-Y UI/export contract, including shuffled headers and Vp labels."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import lasio
import numpy as np
import segyio
from PyQt5 import QtWidgets as Q
from seismic_inversion.viewer.core import Survey, SurveyPair, export_pair
from seismic_inversion.viewer.app import Viewer
from seismic_inversion.fourd.data import PairedData
import test_viewer as fixtures


class PairTests(unittest.TestCase):
    def fixture_with_extents(self, root, baseline_time, monitor_time):
        original, records = self.fixture(root)
        surveys = []
        for role, times, order in [('base_window', baseline_time, np.arange(original.baseline.n)),
                                    ('monitor_window', monitor_time, [3, 5, 1, 0, 4, 2])]:
            path = root / f'{role}.sgy'
            spec = segyio.spec(); spec.format = 5; spec.tracecount = len(order); spec.samples = times
            with original.baseline.open() as source, segyio.create(str(path), spec) as target:
                target.bin = source.bin
                target.bin[segyio.BinField.Interval] = int((times[1] - times[0]) * 1000)
                target.bin[segyio.BinField.Samples] = len(times)
                for i, source_id in enumerate(order):
                    target.header[i] = source.header[int(source_id)]
                    target.header[i][segyio.TraceField.DelayRecordingTime] = int(times[0])
                    target.header[i][segyio.TraceField.TRACE_SAMPLE_INTERVAL] = int((times[1] - times[0]) * 1000)
                    target.header[i][segyio.TraceField.TRACE_SAMPLE_COUNT] = len(times)
                    trace = 100 * source_id + times
                    target.trace[i] = np.asarray(trace if role == 'base_window' else 2 * trace + 1, dtype=np.float32)
            surveys.append(Survey(path, original.baseline.top_path, original.baseline.base_path))
        return surveys, records

    def test_match_first_common_time_with_different_extents(self):
        with tempfile.TemporaryDirectory() as tmp:
            for reverse in (False, True):
                root = Path(tmp) / str(reverse); root.mkdir()
                btime, mtime = np.arange(2, 12, 2), np.arange(0, 10, 2)
                if reverse:
                    btime, mtime = mtime, btime
                surveys, records = self.fixture_with_extents(root, btime, mtime)
                pair = SurveyPair(*surveys)
                time = np.array([2, 4, 6, 8])
                np.testing.assert_array_equal(pair.time, time)
                np.testing.assert_array_equal(surveys[0].time, btime)
                np.testing.assert_array_equal(surveys[1].time, mtime)
                ids = np.array([3, 0, 5])
                base = 100 * ids[:, None] + time
                for mode, expected in [('baseline', base), ('monitor', 2 * base + 1), ('difference', base + 1)]:
                    view = pair.views[mode]
                    np.testing.assert_array_equal(view.time, time)
                    np.testing.assert_array_equal(view.traces(ids), expected)
                    for sample in range(len(time)):
                        np.testing.assert_array_equal(view.time_slice(ids, sample), expected[:, sample])
                output = root / 'paired'
                metadata = export_pair(pair, output, wells=records, monitor_curve='VP2024', temporal=False,
                                       spatial=True, resample_wells=True, write_segy=True)
                self.assertEqual(metadata['time_alignment']['common_range_ms'], [2, 8])
                for role, original_time in [('baseline', btime), ('monitor', mtime)]:
                    np.testing.assert_array_equal(np.load(output / 'time_ms.npy'), time)
                    with segyio.open(str(output / f'seismic_{role}.sgy'), ignore_geometry=True) as source:
                        np.testing.assert_array_equal(source.samples, time)
                        self.assertEqual(source.header[0][segyio.TraceField.DelayRecordingTime], 2)
                        np.testing.assert_array_equal(source.trace.raw[:], np.load(output / f'seismic_{role}.npy')[:, 0])
                b = np.load(output / 'seismic_baseline.npy')
                m = np.load(output / 'seismic_monitor.npy')
                np.testing.assert_array_equal(m, 2 * b + 1)
                data = PairedData({'data': dict(pair=str(output),
                                                registered=True, time_convention='TWT', vp_unit='m/s'),
                                   'sampling': {'dt_ms': 2.}})
                self.assertEqual(len(data.dataset('all')), len(b))
                del data

    def test_common_time_rejects_no_overlap_one_sample_and_different_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index, mtime in enumerate([np.arange(10, 20, 2), np.arange(8, 18, 2), np.arange(0, 20, 4)]):
                root = Path(tmp) / str(index); root.mkdir()
                surveys, _ = self.fixture_with_extents(root, np.arange(0, 10, 2), mtime)
                with self.assertRaises(ValueError):
                    SurveyPair(*surveys)

    def test_ui_uses_common_time_for_sliders_and_console(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            surveys, _ = self.fixture_with_extents(Path(tmp), np.arange(2, 12, 2), np.arange(0, 10, 2))
            viewer = Viewer()
            try:
                viewer.loaded(SurveyPair(*surveys))
                viewer.temporal.setChecked(False)
                viewer._draw()
                self.assertEqual((viewer.time_min.value(), viewer.time_max.value()), (2, 8))
                self.assertEqual(viewer.sliders['time'].maximum(), 3)
                viewer.seismic_view.setCurrentIndex(1); viewer._draw()
                np.testing.assert_array_equal(viewer.console_trace(0), [5, 9, 13, 17])
                self.assertEqual(viewer.console_arrays['cube_monitor'].shape, (6, 4))
                self.assertIn('Faixa comum: 2–8 ms', viewer.info.text())
                viewer.canvas.draw()
            finally:
                viewer.timer.stop(); viewer.close()

    def fixture(self, root):
        baseline = fixtures.ViewerTests().fixture(root)
        order = np.array([3, 5, 1, 0, 4, 2])
        path = root/'monitor.sgy'
        spec = segyio.spec(); spec.format = 5; spec.tracecount = baseline.n; spec.samples = baseline.time
        with baseline.open() as source, segyio.create(str(path), spec) as target:
            target.bin = source.bin
            for i, source_id in enumerate(order):
                target.header[i] = source.header[int(source_id)]
                target.trace[i] = 2*np.asarray(source.trace[int(source_id)])+1
        monitor = Survey(path, baseline.top_path, baseline.base_path)
        records = []
        for i, trace in enumerate([0, 1, 3]):
            las = lasio.LASFile()
            las.append_curve('DEPT', np.arange(5)+100, unit='m')
            las.append_curve('Time', baseline.time, unit='ms')
            las.append_curve('VP2013', np.arange(5)*10+2000+i, unit='m/s')
            las.append_curve('VP2024', np.arange(5)*10+2100+i, unit='m/s')
            path = root/f'W{i}.las'; las.write(str(path), version=2)
            records.append(dict(path=str(path), x=float(baseline.xy[trace, 0]),
                                y=float(baseline.xy[trace, 1]), split=['train', 'val', 'test'][i],
                                curve='VP2013', time_curve='Time', max_distance=.01))
        return SurveyPair(baseline, monitor), records

    def test_pair_views_export_and_training_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); pair, records = self.fixture(root)
            ids = np.arange(pair.baseline.n)
            a = pair.views['baseline'].traces(ids)
            np.testing.assert_array_equal(pair.views['monitor'].traces(ids), 2*a+1)
            np.testing.assert_array_equal(pair.views['difference'].traces(ids), a+1)
            for mode, view in pair.views.items():
                np.testing.assert_array_equal(view.time_slice(ids, 2), view.traces(ids)[:, 2])
            for crop in (False, True):
                output = root/f'pair_{crop}'
                m = export_pair(pair, output, wells=records, monitor_curve='VP2024',
                                spatial=True, temporal=crop, resample_wells=True, write_segy=True,
                                time_range_ms=(2, 6))
                self.assertTrue(m['complete'])
                x = np.load(output/'seismic_baseline.npy')
                y = np.load(output/'seismic_monitor.npy')
                np.testing.assert_array_equal(y, 2*x+1)  # same zone for this fixture
                self.assertEqual(np.load(output/'xy.npy').shape, (len(x), 2))
                self.assertEqual(np.load(output/'source_trace_indices.npy').shape, (len(x), 2))
                self.assertFalse(any(path.is_dir() for path in output.iterdir()))
                for split in ('train', 'val', 'test'):
                    self.assertEqual(len(list(output.rglob(f'{split}_idxs.npy'))), 1)
                self.assertEqual(len(m['wells']), 3)
                self.assertIn('baseline', m['wells'][0]['surveys'])
                self.assertIn('monitor', m['wells'][0]['surveys'])
                for role in ('baseline', 'monitor'):
                    with segyio.open(str(output/f'seismic_{role}.sgy'), ignore_geometry=True) as source:
                        np.testing.assert_array_equal(np.stack([trace.copy() for trace in source.trace[:]]), np.load(output/f'seismic_{role}.npy')[:, 0])
                self.assertTrue((output/'training_data.yaml').exists())
                config = {'data': dict(pair=str(output),
                                      registered=True, time_convention='TWT', vp_unit='m/s'),
                          'sampling': {'dt_ms': 2.}}
                data = PairedData(config)
                self.assertEqual(len(data.dataset('all')), len(x))
                self.assertTrue(set(data.train_indices).isdisjoint(set(data.splits['val']) | set(data.splits['test'])))
                row = data.item(int(data.splits['train'][0]), labels=True)
                mask = row['vp_mask'].all(dim=0)
                np.testing.assert_array_equal((row['vp'][1]-row['vp'][0])[mask], 100)
                del data
                with self.assertRaises(FileExistsError):
                    export_pair(pair, output)

    def test_reject_mismatch_and_missing_curve_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); pair, records = self.fixture(root)
            with self.assertRaises(ValueError):
                SurveyPair(pair.baseline, pair.baseline)
            pair.monitor.time = pair.monitor.time+1
            with self.assertRaisesRegex(ValueError, 'grade temporal'):
                SurveyPair(pair.baseline, pair.monitor)
            pair.monitor.time -= 1
            with self.assertRaises((ValueError, KeyError)):
                export_pair(pair, root/'missing', wells=records, monitor_curve='MISSING', resample_wells=True)
            self.assertFalse((root/'missing').exists())
            pair.monitor.xy += 10000
            pair.monitor.tree = __import__('scipy').spatial.cKDTree(pair.monitor.xy)
            with self.assertRaisesRegex(ValueError, 'coordenadas'):
                SurveyPair(pair.baseline, pair.monitor)

    def test_shared_wells_keep_distinct_vp_masks_and_yaml_loads(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); pair, records = self.fixture(root)
            las = lasio.read(records[0]['path'])
            las['VP2024'][2] = np.nan
            las.write(records[0]['path'], version=2)
            output = root/'shared'
            metadata = export_pair(pair, output, wells=records, monitor_curve='VP2024', resample_wells=True)
            self.assertEqual(metadata['schema_version'], 2)
            self.assertTrue(np.load(output/'vp_mask_baseline.npy')[0, 0, 1])
            self.assertFalse(np.load(output/'vp_mask_monitor.npy')[0, 0, 1])
            config = yaml.safe_load((output/'training_data.yaml').read_text())
            self.assertEqual(config['data']['event_registration'], 'learned')
            self.assertEqual(config['data']['label_time_coordinate'], 'unspecified')
            self.assertNotIn('registered', config['data'])
            with self.assertRaisesRegex(ValueError, 'label_time_coordinate'):
                PairedData(config)
            # This controlled fixture's labels share baseline TWT, as confirmed
            # separately by the researcher for the actual UNISIM experiment.
            config['data']['label_time_coordinate'] = 'baseline'
            self.assertEqual(config['data']['pair'], str(output.resolve()))
            self.assertNotIn('baseline', config['data'])
            data = PairedData(config)
            self.assertEqual(data.labels[0].keys(), data.labels[1].keys())
            self.assertTrue(set(data.train_indices).isdisjoint(set(data.splits['val']) | set(data.splits['test'])))
            self.assertEqual(data.raw(0)[0].shape[0], 2)
            del data

    def test_incomplete_pair_marked_and_rejected(self):
        from seismic_inversion.viewer.core import export_bundle as original
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); pair, records = self.fixture(root)
            def fail_monitor(survey, output, **kwargs):
                if Path(output).name == 'monitor' and not kwargs.get('_validate_only'):
                    raise OSError('controlled write failure')
                return original(survey, output, **kwargs)
            with patch('seismic_inversion.viewer.core.export_bundle', side_effect=fail_monitor), self.assertRaises(OSError):
                export_pair(pair, root/'partial', wells=records, monitor_curve='VP2024', resample_wells=True)
            manifest = json.loads((root/'partial/pair.json').read_text())
            self.assertFalse(manifest['complete'])
            from seismic_inversion.fourd.data import Survey as ExportedSurvey
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                ExportedSurvey(root/'partial', 2., role='baseline')

    def test_ui_load_switch_and_export_both_from_monitor_view(self):
        app = Q.QApplication.instance() or Q.QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); pair, records = self.fixture(root)
            viewer = Viewer()
            try:
                viewer.paths['seismic'].setText(str(pair.baseline.path))
                viewer.paths['monitor'].setText(str(pair.monitor.path))
                viewer.paths['top'].setText(str(pair.baseline.top_path))
                viewer.paths['base'].setText(str(pair.baseline.base_path))
                jobs = []
                viewer.start = lambda operation, callback: jobs.append((operation, callback))
                viewer.load(); operation, callback = jobs.pop(); callback(operation(lambda *a: None))
                self.assertIsNotNone(viewer.pair)
                viewer.add_well_paths([w['path'] for w in records])
                for i, w in enumerate(records):
                    viewer.wells.item(i, 1).setText(str(w['x'])); viewer.wells.item(i, 2).setText(str(w['y']))
                    viewer.wells.cellWidget(i, 3).setCurrentText(w['split'])
                viewer.curve.setCurrentText('VP2013'); viewer.monitor_curve.setCurrentText('VP2024')
                viewer.training.setChecked(True); viewer.resample_enabled.setChecked(True)
                base = viewer.console_trace(0)
                for index in (1, 2, 0, 1):
                    viewer.seismic_view.setCurrentIndex(index); viewer._draw()
                    expected = {0: base, 1: 2*base+1, 2: base+1}[index]
                    np.testing.assert_array_equal(viewer.console_trace(0), expected)
                    self.assertFalse(viewer.well_plot_errors)
                self.assertEqual(viewer.display_curve(), 'VP2024')
                with patch.object(Q.QFileDialog, 'getExistingDirectory', return_value=str(root)):
                    viewer.export()
                self.assertEqual(len(jobs), 1)
                metadata = jobs[0][0](lambda *args: None)
                self.assertTrue(metadata['complete'])
                folder = next(root.glob('viewer_4d_*'))
                b = np.load(folder/'vp_baseline.npy')
                m = np.load(folder/'vp_monitor.npy')
                valid = np.load(folder/'vp_mask_baseline.npy')
                np.testing.assert_array_equal((m-b)[valid], 100)
                viewer.canvas.draw()
                viewer.loaded(pair.baseline)
                self.assertIsNone(viewer.pair)
                self.assertFalse(viewer.seismic_view.isEnabled())
            finally:
                viewer.timer.stop(); viewer.close()


if __name__ == '__main__':
    unittest.main()
