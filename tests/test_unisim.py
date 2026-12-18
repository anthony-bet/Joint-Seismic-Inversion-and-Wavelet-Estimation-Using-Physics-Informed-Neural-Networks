"""Controlled geometry, interval-boundary, and trace-order checks."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import segyio

from seismic_inversion.data.unisim import interval_mask, load_unisim, read_cps3, save_prepared


class UnisimPreparationTests(unittest.TestCase):
    def test_spatial_crop_preserves_time_samples_outside_interval(self):
        time = np.arange(0, 10, 2)
        cube = np.arange(4 * 5 * 5, dtype=np.float32).reshape(4, 5, 5)
        top = np.full((4, 5), np.nan)
        base = top.copy()
        top[1:3, 2:4] = 2
        base[1:3, 2:4] = 6
        ix, iy = np.indices(top.shape)
        data = dict(cube=cube, mask=interval_mask(time, top, base), time_ms=time,
                    top_ms=top, base_ms=base, x=np.arange(4), y=np.arange(5),
                    trace_ix=ix.ravel(), trace_iy=iy.ravel(), text_header="toy")
        with tempfile.TemporaryDirectory() as temporary:
            arrays, metadata = save_prepared(data, Path(temporary) / "output", [])
            self.assertEqual(arrays["seismic_cube"].shape, (2, 2, 5))
            self.assertEqual(metadata["crop_start_stop"], [[1, 3], [2, 4], [0, 5]])
            np.testing.assert_array_equal(arrays["time_ms"], time)
            np.testing.assert_array_equal(arrays["seismic_cube"], cube[1:3, 2:4, :])
            self.assertFalse(arrays["seismic_mask_cube"][..., 0].any())
            self.assertFalse(arrays["seismic_mask_cube"][..., -1].any())
            self.assertTrue(arrays["seismic_mask_cube"][..., 1:4].all())

    def test_boundaries_missing_crossed_and_outside(self):
        mask = interval_mask(np.array([0, 2, 4, 6]),
                             [2, np.nan, 6, 10, 1], [4, 4, 2, 12, 5])
        np.testing.assert_array_equal(mask, [
            [False, True, True, False], [False] * 4,
            [False] * 4, [False] * 4, [False, True, True, False],
        ])

    def test_asymmetric_grid_and_shuffled_segy_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Columns run from maximum Y to minimum Y: deliberately asymmetric.
            header = ("FSASCI 0 1 COMPUTED 0 1e30\nFSATTR 0 0\n"
                      "FSLIMI 100 125 200 250 0 6\nFSNROW 3 2\n"
                      "FSXINC 25 25\n->surface\n")
            top = root / "top"
            base = root / "base"
            top.write_text(header + "4 2 0 1e30 4 2\n")
            base.write_text(header + "6 4 2 1e30 6 4\n")
            np.testing.assert_allclose(read_cps3(top)["time_ms"],
                                       [[0, 2, 4], [2, 4, np.nan]], equal_nan=True)
            path = root / "toy.sgy"
            spec = segyio.spec()
            spec.format = 5
            spec.sorting = 2
            spec.samples = [0, 2, 4, 6]
            spec.tracecount = 6
            nodes = [(1, 1), (0, 2), (1, 2), (0, 0), (1, 0), (0, 1)]
            with segyio.create(str(path), spec) as target:
                target.bin[segyio.BinField.Interval] = 2000
                for i, (ix, iy) in enumerate(nodes):
                    target.header[i] = {
                        segyio.TraceField.SourceX: 10 * (100 + 25 * ix),
                        segyio.TraceField.SourceY: 10 * (200 + 25 * iy),
                        segyio.TraceField.SourceGroupScalar: -10,
                        segyio.TraceField.DelayRecordingTime: 0,
                        segyio.TraceField.TRACE_SAMPLE_INTERVAL: 2000,
                    }
                    target.trace[i] = np.arange(4, dtype=np.float32) + i * 10
            data = load_unisim(path, top, base)
            self.assertEqual(data["cube"].shape, (2, 3, 4))
            np.testing.assert_array_equal(data["cube"][0, 0], [30, 31, 32, 33])
            self.assertFalse(data["mask"][1, 2].any())
            arrays, _ = save_prepared(data, root / "output", [path, top, base])
            np.testing.assert_array_equal(arrays["source_trace_indices"], [0, 1, 3, 4, 5])
            np.testing.assert_array_equal(arrays["seismic"][2, 0], [30, 31, 32, 33])
            with self.assertRaises(FileExistsError):
                save_prepared(data, root / "output", [path, top, base])


if __name__ == "__main__":
    unittest.main()
