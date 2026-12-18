"""Actual SEG-Y round-trip: reordered/cropped geometry, units and masks."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import segyio
import yaml

from seismic_inversion.fourd.segy_export import export_prediction_segy
from seismic_inversion.fourd.shifts import cumulative_time_shift, shift_metadata


class SegyExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.pair = self.root/'pair'
        self.prediction = self.root/'prediction'
        self.training = self.root/'training'
        for folder in (self.pair, self.prediction, self.training):
            folder.mkdir()
        self.source = self.root/'source.sgy'
        spec = segyio.spec()
        spec.tracecount, spec.format, spec.samples = 4, 1, np.arange(2000, 2022, 2)
        with segyio.create(str(self.source), spec) as source:
            for i in range(4):
                source.header[i] = {
                    segyio.TraceField.SourceX: 10000+i*250,
                    segyio.TraceField.SourceY: 20000+i*500,
                    segyio.TraceField.SourceGroupScalar: -10,
                    segyio.TraceField.CoordinateUnits: 1,
                    segyio.TraceField.INLINE_3D: 101+i,
                    segyio.TraceField.CROSSLINE_3D: 201+i,
                    segyio.TraceField.DelayRecordingTime: 2000,
                    segyio.TraceField.TRACE_SAMPLE_COUNT: 11,
                    segyio.TraceField.TRACE_SAMPLE_INTERVAL: 2000}
                source.trace[i] = np.full(11, i, dtype=np.float32)
        self.source_bytes = self.source.read_bytes()
        self.ids = np.array([3, 0, 2], dtype=np.int64)
        self.time = np.arange(2004, 2014, 2, dtype=float)
        self.xy = np.column_stack((1000+self.ids*25, 2000+self.ids*50)).astype(float)
        np.save(self.pair/'source_trace_indices.npy', np.column_stack((self.ids, [0, 2, 1])))
        self.roi = np.ones((3, 1, 5), dtype=bool)
        self.roi[1, 0, 0] = False
        np.save(self.pair/'seismic_mask.npy', self.roi)
        for folder in (self.pair, self.prediction):
            np.save(folder/'xy.npy', self.xy)
            np.save(folder/'time_ms.npy', self.time)
        np.save(self.prediction/'source_trace_indices.npy', self.ids)
        self.valid = np.ones((3, 2, 5), dtype=bool)
        self.valid[:, :, [0, -1]] = False
        self.valid[0, 1, 2] = False
        np.save(self.prediction/'seismic_valid_mask.npy', self.valid)
        base = np.arange(15, dtype=np.float32).reshape(3, 1, 5)
        self.arrays = {'vp_base': 2000+base, 'vp_monitor': 2010+base,
                       'delta_vp': np.full_like(base, 10),
                       'time_shift_interval_ms': -.01*(1+base),
                       'seismic_base_estimated': base/10,
                       'seismic_monitor_estimated': base/10+.05}
        self.arrays['time_shift_ms'] = cumulative_time_shift(
            self.arrays['time_shift_interval_ms'], self.roi).astype(np.float32)
        for name, values in self.arrays.items():
            np.save(self.prediction/f'{name}.npy', values)
        (self.pair/'pair.json').write_text(json.dumps({
            'complete': True, 'layout': 'shared_pair', 'xy_header_bytes': [73, 77],
            'sources': {'baseline': {'path': str(self.source)}}}), encoding='utf-8')
        (self.training/'config.yaml').write_text(yaml.safe_dump({
            'data': {'pair': str(self.pair)}}), encoding='utf-8')
        self.meta = {'complete': True, 'checkpoint': str(self.training/'best.ckpt')}
        (self.prediction/'metadata.json').write_text(json.dumps(self.meta), encoding='utf-8')

    def test_native_products_keep_continuous_shift_and_declared_coordinates(self):
        self.meta.update(flow='native_registration_v2',time_shift=shift_metadata(0.,True))
        (self.prediction/'metadata.json').write_text(json.dumps(self.meta),encoding='utf-8')
        shift_mask = np.ones_like(self.roi)
        cumulative = cumulative_time_shift(self.arrays['time_shift_interval_ms'],shift_mask).astype(np.float32)
        np.save(self.prediction/'time_shift_ms.npy',cumulative)
        np.save(self.prediction/'time_shift_valid_mask.npy',shift_mask)
        aligned = self.arrays['seismic_monitor_estimated']*.5
        aligned_mask = shift_mask.copy(); aligned_mask[..., -1]=False
        np.save(self.prediction/'aligned_seismic_valid_mask.npy',aligned_mask)
        np.save(self.prediction/'seismic_monitor_aligned_to_base.npy',aligned)
        output = export_prediction_segy(self.prediction)
        manifest = json.loads((output/'manifest.json').read_text())
        self.assertTrue(manifest['complete']); self.assertEqual(len(manifest['products']),14)
        self.assertEqual(manifest['shift']['integration'],'continuous_context')
        self.assertEqual(manifest['products']['vp_monitor']['time_coordinate'],'baseline')
        self.assertEqual(manifest['products']['seismic_monitor_estimated']['time_coordinate'],'native_monitor')
        with segyio.open(str(output/'time_shift_ms.sgy'),ignore_geometry=True) as result:
            np.testing.assert_array_equal(result.trace.raw[:],cumulative[:,0])
            self.assertNotEqual(result.trace[1][1],0.) # ROI starts here; do not reset
        with segyio.open(str(output/'seismic_monitor_aligned_to_base.sgy'),ignore_geometry=True) as result:
            np.testing.assert_array_equal(result.trace.raw[:],np.where(aligned_mask,aligned,0)[:,0])

    def test_all_products_roundtrip_geometry_time_and_masks(self):
        output = export_prediction_segy(self.prediction)
        manifest = json.loads((output/'manifest.json').read_text())
        self.assertTrue(manifest['complete'])
        self.assertEqual(len(list(output.glob('*.sgy'))), 9)
        self.assertEqual(manifest['products']['vp_base']['unit'], 'm/s')
        self.assertIn('cumulative', manifest['products']['time_shift_ms']['unit'])
        self.assertNotIn('time_shift_interval_ms', manifest['products'])
        self.assertFalse((output/'time_shift_interval_ms.sgy').exists())
        self.assertEqual(manifest['shift']['datum_ms'], 0.)
        for name, product in manifest['products'].items():
            with self.subTest(product=name), segyio.open(str(output/product['file']), ignore_geometry=True) as result:
                mask = self.roi[:, 0].copy()
                if product['validity'] == 'seismic':
                    mask &= self.valid.all(axis=1)
                if name.endswith('valid_mask'):
                    expected = mask.astype(np.float32)
                else:
                    if name == 'time_shift_ms':
                        expected = np.array([[0., -.01, -.03, -.06, -.10],
                                             [0., 0., -.07, -.15, -.24],
                                             [0., -.11, -.23, -.36, -.50]], dtype=np.float32)
                    elif name == 'seismic_difference_estimated':
                        data = self.arrays['seismic_monitor_estimated']-self.arrays['seismic_base_estimated']
                    else:
                        data = self.arrays[name]
                    if name != 'time_shift_ms':
                        expected = np.where(mask, data[:, 0], 0)
                np.testing.assert_allclose(result.trace.raw[:], expected, atol=1e-7, rtol=0)
                np.testing.assert_array_equal(result.samples, self.time)
                self.assertEqual(result.bin[segyio.BinField.Format], 5)
                self.assertEqual(result.bin[segyio.BinField.Samples], 5)
                self.assertEqual(result.bin[segyio.BinField.Interval], 2000)
                np.testing.assert_array_equal(result.attributes(segyio.TraceField.DelayRecordingTime)[:], [2004]*3)
                np.testing.assert_array_equal(result.attributes(segyio.TraceField.TRACE_SAMPLE_COUNT)[:], [5]*3)
                np.testing.assert_array_equal(result.attributes(segyio.TraceField.TRACE_SAMPLE_INTERVAL)[:], [2000]*3)
                np.testing.assert_array_equal(result.attributes(segyio.TraceField.SourceX)[:], 10000+self.ids*250)
                np.testing.assert_array_equal(result.attributes(segyio.TraceField.SourceGroupScalar)[:], [-10]*3)
                np.testing.assert_array_equal(result.attributes(segyio.TraceField.INLINE_3D)[:], 101+self.ids)
                np.testing.assert_array_equal(result.attributes(segyio.TraceField.CROSSLINE_3D)[:], 201+self.ids)
                self.assertTrue(product['verified'])
        self.assertEqual(self.source.read_bytes(), self.source_bytes)
        np.testing.assert_array_equal(np.load(self.prediction/'vp_base.npy'), self.arrays['vp_base'])
        with self.assertRaises(FileExistsError):
            export_prediction_segy(self.prediction)

    def test_nonfinite_valid_samples_leave_incomplete_manifest(self):
        values = self.arrays['vp_base'].copy()
        values[0, 0, 1] = np.nan
        np.save(self.prediction/'vp_base.npy', values)
        with self.assertRaisesRegex(ValueError, 'Nonfinite valid samples'):
            export_prediction_segy(self.prediction)
        manifest = json.loads((self.prediction/'segy/manifest.json').read_text())
        self.assertFalse(manifest['complete'])
        self.assertIn('Nonfinite', manifest['error'])
        self.assertFalse((self.prediction/'segy/vp_base.sgy').exists())

    def test_incorrect_saved_cumulative_shift_is_not_exported(self):
        # A raw delta array renamed as cumulative must be rejected.
        np.save(self.prediction/'time_shift_ms.npy', self.arrays['time_shift_interval_ms'])
        with self.assertRaisesRegex(ValueError, 'does not match interval integration'):
            export_prediction_segy(self.prediction)
        manifest = json.loads((self.prediction/'segy/manifest.json').read_text())
        self.assertFalse(manifest['complete'])
        self.assertFalse((self.prediction/'segy/time_shift_ms.sgy').exists())

    def test_legacy_delta_only_arrays_are_integrated_on_export(self):
        (self.prediction/'time_shift_ms.npy').unlink()
        output = export_prediction_segy(self.prediction)
        manifest = json.loads((output/'manifest.json').read_text())
        self.assertIn('computed during export', manifest['shift']['cumulative_source'])
        with segyio.open(str(output/'time_shift_ms.sgy'), ignore_geometry=True) as result:
            np.testing.assert_allclose(result.trace[0], [0., -.01, -.03, -.06, -.1], atol=1e-7, rtol=0)

    def test_incomplete_or_mismatched_geometry_is_rejected_before_writing(self):
        path = self.prediction/'metadata.json'
        path.write_text(json.dumps({**self.meta, 'complete': False}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'not complete'):
            export_prediction_segy(self.prediction)
        path.write_text(json.dumps(self.meta), encoding='utf-8')
        np.save(self.prediction/'source_trace_indices.npy', self.ids[::-1])
        with self.assertRaisesRegex(ValueError, 'source IDs'):
            export_prediction_segy(self.prediction)
        np.save(self.prediction/'source_trace_indices.npy', self.ids)
        self.xy[:, 0] += 1
        for folder in (self.pair, self.prediction):
            np.save(folder/'xy.npy', self.xy)
        with self.assertRaisesRegex(ValueError, 'headers do not reproduce'):
            export_prediction_segy(self.prediction)
        self.assertFalse((self.prediction/'segy').exists())

    def test_unrepresentable_time_origin_is_rejected(self):
        np.save(self.prediction/'time_ms.npy', self.time+.01)
        with self.assertRaisesRegex(ValueError, 'TWT origin'):
            export_prediction_segy(self.prediction)
        self.assertFalse((self.prediction/'segy').exists())


if __name__ == '__main__':
    unittest.main()
