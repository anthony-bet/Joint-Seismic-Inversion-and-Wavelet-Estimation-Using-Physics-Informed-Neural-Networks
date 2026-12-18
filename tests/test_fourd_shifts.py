"""Event shift integration: interval indexing, datum, gaps and sampling."""
import unittest
import numpy as np
from seismic_inversion.fourd.shifts import cumulative_time_shift


class ShiftIntegrationTests(unittest.TestCase):
    def test_constant_interval_and_event_indexing(self):
        delta = np.full((2, 1, 5), -.2)
        s = cumulative_time_shift(delta, np.ones_like(delta, dtype=bool))
        np.testing.assert_allclose(s[0, 0], [0, -.2, -.4, -.6, -.8], atol=1e-12)
        np.testing.assert_allclose(np.diff(s, axis=-1), delta[..., :-1], atol=1e-12)

    def test_gap_resets_datum_without_integrating_invalid_intervals(self):
        delta = np.array([-1., -2., np.nan, -4., -5., np.nan])
        mask = np.array([1, 1, 0, 1, 1, 1], dtype=bool)
        s = cumulative_time_shift(delta, mask, datum_ms=8.)
        np.testing.assert_allclose(s, [8., 7., np.nan, 8., 4., -1.], equal_nan=True)

    def test_sampling_invariant_shift_at_corresponding_events(self):
        s2 = cumulative_time_shift(np.full(5, -.1), np.ones(5, dtype=bool))
        s4 = cumulative_time_shift(np.full(3, -.2), np.ones(3, dtype=bool))
        np.testing.assert_allclose(s2[::2], s4, atol=1e-12)

    def test_empty_roi_nonfinite_inputs_and_shapes(self):
        self.assertTrue(np.isnan(cumulative_time_shift([np.nan]*3, [False]*3)).all())
        with self.assertRaisesRegex(ValueError, 'Nonfinite interval'):
            cumulative_time_shift([np.nan, 0.], [True, True])
        with self.assertRaises(ValueError):
            cumulative_time_shift([0., 0.], [True])
        with self.assertRaises(ValueError):
            cumulative_time_shift([0., 0.], [True, True], datum_ms=np.nan)


if __name__ == '__main__':
    unittest.main()
