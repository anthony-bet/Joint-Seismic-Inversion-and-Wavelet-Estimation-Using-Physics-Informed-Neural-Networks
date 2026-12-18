"""Small controlled SEG-Y/LAS checks; no research outputs are overwritten."""
import tempfile
from pathlib import Path
import unittest
import json
import numpy as np
import segyio
import lasio
from seismic_inversion.viewer.core import Survey, interval_mask, resample_log, export_bundle, well_xy
from seismic_inversion.viewer.dataset import PreparedBundle


class ViewerTests(unittest.TestCase):
    def fixture(self, root):
        header = ('FSASCI 0 1 COMPUTED 0 1e30\nFSATTR 0 0\n'
                  'FSLIMI 100 125 200 250 0 6\nFSNROW 3 2\nFSXINC 25 25\n->surface\n')
        for name, data in [('top', '2 2 2 1e30 2 2'), ('base', '6 6 6 1e30 6 6')]:
            (root / name).write_text(header + data)
        spec = segyio.spec(); spec.format = 5; spec.tracecount = 6; spec.samples = [0, 2, 4, 6, 8]
        nodes = [(1, 1), (0, 2), (1, 2), (0, 0), (1, 0), (0, 1)]
        with segyio.create(str(root / 'toy.sgy'), spec) as f:
            f.bin[segyio.BinField.Interval] = 2000
            for i, (ix, iy) in enumerate(nodes):
                f.header[i] = {segyio.TraceField.SourceX: 10 * (100 + 25 * ix), segyio.TraceField.SourceY: 10 * (200 + 25 * iy), segyio.TraceField.SourceGroupScalar: -10, segyio.TraceField.TRACE_SAMPLE_INTERVAL: 2000}
                f.trace[i] = np.arange(5, dtype=np.float32) + i * 10
        return Survey(root / 'toy.sgy', root / 'top', root / 'base')

    def test_masks_and_null_log_gaps(self):
        np.testing.assert_array_equal(interval_mask(np.array([0, 2, 4, 6]), [2, np.nan, 6], [4, 4, 2]), [[0, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        values = resample_log(np.arange(5), [1, 2, np.nan, 4, 5], np.arange(0, 4.5, .5))
        self.assertTrue(np.isnan(values[3:6]).all())
        with self.assertRaises(ValueError):
            resample_log([0, 0], [1, 2], [0])

    def test_filters_and_segy_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); s = self.fixture(root)
            self.assertEqual(s.covered.sum(), 5)
            for spatial in (False, True):
                for temporal in (False, True):
                    out = root / f'{spatial}_{temporal}'
                    meta = export_bundle(s, out, spatial=spatial, temporal=temporal, write_segy=True)
                    ids = np.load(out / 'source_trace_indices.npy')
                    t = np.load(out / 'time_ms.npy')
                    array = np.load(out / 'seismic.npy')
                    mask = np.load(out / 'seismic_mask.npy')
                    self.assertEqual(len(ids), 5 if spatial else 6)
                    self.assertEqual(len(t), 3 if temporal else 5)
                    expected = s.traces(ids)[:, 1:4] if temporal else s.traces(ids)
                    np.testing.assert_array_equal(array[:, 0], np.where(mask[:, 0], expected, 0) if temporal else expected)
                    with segyio.open(str(out / 'seismic.sgy'), ignore_geometry=True) as f:
                        np.testing.assert_array_equal(f.samples, t)
                        np.testing.assert_array_equal(f.trace.raw[:], array[:, 0])
                    self.assertTrue(meta['complete'])
                    with self.assertRaises(FileExistsError):
                        export_bundle(s, out)

    def test_whole_well_splits_and_time_conversion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); s = self.fixture(root)
            records = []
            for i, split in enumerate(('train', 'val', 'test')):
                trace = [0, 1, 3][i]
                las = lasio.LASFile()
                las.append_curve('DEPT', [100, 101, 102], unit='m')
                las.append_curve('Time', [1, 2, 3], unit='ms')
                las.append_curve('IP', [10, 20, 30], unit='test')
                path = root / f'{i}.las'
                las.write(str(path), version=2)
                self.assertIsNone(well_xy(las))
                records.append(dict(path=str(path), x=float(s.xy[trace, 0]), y=float(s.xy[trace, 1]), curve='IP', time_curve='Time', time_scale=2, split=split, max_distance=1))
            out = root / 'bundle'
            export_bundle(s, out, wells=records, resample_wells=True)
            np.testing.assert_array_equal(np.load(out / 'labeled_impedance.npy')[0, 0], [10, 20, 30])
            for i, split in enumerate(('train', 'val', 'test')):
                np.testing.assert_array_equal(np.load(out / f'{split}_idxs.npy'), [i])
            ids = np.load(out / 'source_trace_indices.npy')
            train = np.load(out / 'unlabeled_train_idxs.npy')
            self.assertNotIn(1, ids[train]); self.assertNotIn(3, ids[train])
            bundle = PreparedBundle(out)
            self.assertEqual(bundle.impedance_stats[0], 20)
            for split in ('train', 'val', 'test', 'unlabeled_train'):
                seismic, impedance, mask = bundle.dataset(split)[0]
                self.assertEqual(tuple(mask.shape), (1, 3))
                self.assertTrue(np.isfinite(seismic.numpy()).all())
                self.assertTrue(np.isfinite(impedance.numpy()).all())
            modified = np.load(out / 'labeled_impedance.npy')
            modified[1:] *= 100
            original_stats = bundle.impedance_stats
            bundle.close()
            np.save(out / 'labeled_impedance.npy', modified)
            other = PreparedBundle(out)
            self.assertEqual(original_stats, other.impedance_stats)
            other.close()
            records[1]['x'], records[1]['y'] = records[0]['x'], records[0]['y']
            with self.assertRaises(ValueError):
                export_bundle(s, root / 'invalid', wells=records, resample_wells=True)

    def test_time_band_intersection_and_absolute_segy_time(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); s = self.fixture(root)
            s.time += 2000
            s.top += 2000; s.base += 2000
            for temporal in (False, True):
                out = root / f'band_{temporal}'
                meta = export_bundle(s, out, temporal=temporal, time_range_ms=(2004, 2008), write_segy=True)
                expected = [2004, 2006] if temporal else [2004, 2006, 2008]
                np.testing.assert_array_equal(np.load(out / 'time_ms.npy'), expected)
                self.assertEqual(meta['requested_time_range_ms'], [2004, 2008])
                self.assertEqual(meta['exported_time_range_ms'], [expected[0], expected[-1]])
                ids = np.load(out / 'source_trace_indices.npy')
                np.testing.assert_array_equal(np.load(out / 'seismic.npy')[:, 0], s.traces(ids)[:, 2:4 if temporal else 5])
                with segyio.open(str(out / 'seismic.sgy'), ignore_geometry=True) as f:
                    np.testing.assert_array_equal(f.samples, expected)
                    self.assertEqual(f.header[0][segyio.TraceField.DelayRecordingTime], 2004)
                    self.assertEqual(f.header[0][segyio.TraceField.TRACE_SAMPLE_COUNT], len(expected))
            for bounds in ((0, 100), (2001, 2001), (2006, 2002), (np.nan, 2006)):
                with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                    export_bundle(s, root / 'invalid_band', time_range_ms=bounds)
            self.assertFalse((root / 'invalid_band').exists())
            # A valid survey band can still be disjoint from the horizon window.
            with self.assertRaises(ValueError):
                export_bundle(s, root / 'outside_horizons', time_range_ms=(2008, 2008))


if __name__ == '__main__':
    unittest.main()
