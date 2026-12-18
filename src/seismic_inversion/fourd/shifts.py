"""Event shifts from predicted interval increments, with an explicit ROI datum."""
import numpy as np


def cumulative_time_shift(interval_ms, mask, datum_ms=0.):
    """Return S[k] on the same grid as delta[k], accumulating previous intervals.

    S[start]=datum; S[k]=datum+sum(delta[start:k]). Each contiguous valid
    segment has its own datum. Never bridge gaps or include delta at its last
    sample (the next event is outside the segment). Invalid outputs are NaN.
    Leading dimensions are arbitrary; time is the final axis. Sum in float64.
    """
    interval = np.asarray(interval_ms)
    valid = np.asarray(mask, dtype=bool)
    if interval.ndim < 1 or interval.shape != valid.shape or not np.isfinite(datum_ms):
        raise ValueError('Require matching interval/mask shapes and a finite shift datum')
    if not interval.shape[-1]:
        raise ValueError('Time axis must be nonempty')
    result = np.full(interval.shape, np.nan, dtype=np.float64)
    for values, selected, target in zip(interval.reshape(-1, interval.shape[-1]),
                                       valid.reshape(-1, valid.shape[-1]),
                                       result.reshape(-1, result.shape[-1])):
        changes = np.diff(np.r_[False, selected, False].astype(np.int8))
        for start, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            increments = values[start:stop-1].astype(np.float64)
            if not np.isfinite(increments).all():
                raise ValueError('Nonfinite interval inside a valid integration segment')
            target[start] = datum_ms
            target[start+1:stop] = datum_ms+np.cumsum(increments)
    return result


def shift_metadata(datum_ms=0., anchored_context=False):
    if not np.isfinite(datum_ms):
        raise ValueError('Shift datum must be finite')
    if anchored_context:
        if datum_ms != 0:
            raise ValueError('Native registration fixes S[0]=0 in the unchanged upper context')
        return dict(unit='ms', quantity='cumulative event shift on baseline time',
            array='time_shift_ms.npy', interval_array='time_shift_interval_ms.npy',
            valid_mask='time_shift_valid_mask.npy', datum_ms=0., integration='continuous_context',
            datum_location='first exported sample; unchanged upper context supplied by researcher',
            formula='S[0]=0; S[k]=sum(delta[0:k]); t_monitor=t_base+S',
            gaps='continuous full context required; no ROI resets',
            invalid_samples='zero placeholders with companion mask in SEG-Y')
    return dict(unit='ms', quantity='cumulative event time shift, relative to ROI segment top',
        array='time_shift_ms.npy', interval_array='time_shift_interval_ms.npy',
        valid_mask='time_shift_valid_mask.npy', datum_ms=float(datum_ms),
        datum_location='first sample of every contiguous common-ROI segment, independently per trace',
        formula='S[start]=datum; S[k]=datum+sum(delta[j], j=start..k-1)',
        invalid_samples='NaN in NumPy; zero placeholders with companion mask in SEG-Y',
        gaps='reset datum at each segment; never integrate across invalid samples',
        interpretation='not an absolute event shift from t=0; no reference shift used')
