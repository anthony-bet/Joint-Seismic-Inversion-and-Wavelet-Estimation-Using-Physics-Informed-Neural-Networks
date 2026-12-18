"""EAGE BLI4D PDF pp. 1-2, Eqs. (2), (4)-(6); discrete conventions below."""
import torch
from torch.nn import functional as F


def convolve_same(signal, wavelet):
    """Mathematical convolution. Center of odd wavelet is zero lag.

    signal [B,C,T], wavelet [1,1,K], output [B,C,T].
    PyTorch performs correlation, so the temporal kernel is reversed.
    """
    if wavelet.ndim != 3 or wavelet.shape[:2] != (1, 1) or wavelet.shape[-1] % 2 != 1:
        raise ValueError('wavelet must be [1,1,K] with odd K')
    b, c, t = signal.shape
    return F.conv1d(signal.reshape(b*c, 1, t), wavelet.flip(-1),
                    padding=wavelet.shape[-1]//2).reshape(b, c, t)


def vp_seismic(vp, wavelet):
    """Eq. (2): (5/8) * (V[k+1]-V[k])/V[k], assigned to upper sample k.

    The final interface is unknown (zero placeholder, never scored).
    No division by dt. Velocities must be physical positive values.
    """
    if not torch.isfinite(vp).all() or (vp <= 0).any():
        raise ValueError('Vp must be finite and positive')
    rc = (5/8) * (vp[..., 1:] - vp[..., :-1]) / vp[..., :-1]
    rc = F.pad(rc, (0, 1))
    return rc, convolve_same(rc, wavelet)


def seismic_valid_mask(mask, kernel_size):
    """Score only samples whose full convolution footprint has valid interfaces."""
    if mask.ndim != 3 or kernel_size % 2 != 1:
        raise ValueError('Expected [B,C,T] mask and odd kernel size')
    valid_rc = F.pad(mask[..., :-1].bool() & mask[..., 1:].bool(), (0, 1))
    shape = mask.shape
    coverage = F.conv1d(valid_rc.float().reshape(-1, 1, shape[-1]),
                        torch.ones(1, 1, kernel_size, device=mask.device),
                        padding=kernel_size//2)
    return (coverage == kernel_size).reshape(shape)


def tau_residual(vp, shift_ms, dt_ms):
    if dt_ms <= 0 or not torch.isfinite(shift_ms).all() or (dt_ms + shift_ms <= 0).any():
        raise ValueError('Require finite interval shift and dt_ms + shift_ms > 0')
    if (vp <= 0).any() or not torch.isfinite(vp).all():
        raise ValueError('Vp must be finite and positive')
    tau_vp = vp[:, 1:2].log() - vp[:, 0:1].log()
    tau_shift = -torch.log1p(shift_ms / dt_ms)
    return tau_vp, tau_shift, tau_vp - tau_shift
