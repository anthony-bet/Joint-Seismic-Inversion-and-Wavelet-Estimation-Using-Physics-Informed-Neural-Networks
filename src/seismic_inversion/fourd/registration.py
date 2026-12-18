"""Native-monitor 4D operators. Base coordinates, TWT ms, positive monotone map.

Reflectivities are discrete interface amplitudes: deposit their amplitudes at
monitor times, then convolve once. Waveform warping is a separate auxiliary
operator and does stretch waveforms. Linear deposition is an explicit numerical
approximation; CUDA scatter accumulation can be nondeterministic.
"""
import math
import torch
from torch.nn import functional as F
from .physics import convolve_same, seismic_valid_mask


def boundary_padding(kernel_size, max_shift_ms, dt_ms):
    if kernel_size < 1 or kernel_size % 2 != 1 or dt_ms <= 0 or not math.isfinite(max_shift_ms) or max_shift_ms <= 0:
        raise ValueError('Need an odd wavelet, positive sampling and finite positive shift cap')
    return kernel_size//2+int(math.ceil(max_shift_ms/dt_ms))+2


def boundary_metadata(model):
    mode = getattr(model, 'boundary_mode', 'valid')
    return dict(mode=mode, padding_samples_each_side=getattr(model, 'padding_samples', 0),
                padding_ms_each_side=getattr(model, 'padding_samples', 0)*model.dt_ms,
                observed_window_samples=model.samples,
                external_context='assumed zero seismic/reflectivity; not observed' if mode == 'zero_padding' else 'missing; edge support excluded',
                outputs='original viewer time window; internal padding never exported')


def predict(model, batch, state=None):
    if getattr(model, 'parameterization', '') == 'base_delta':
        return model(batch['input'], state, change_mask=batch.get('change_mask'))
    return model(batch['input'], state)


def interval_to_shift(interval_ms):
    """S[0]=0; sum previous intervals over continuous context, never ROI resets."""
    return F.pad(interval_ms[..., :-1].double().cumsum(-1), (1, 0)).to(interval_ms.dtype)


def physical_residual(vp, interval_ms, dt_ms):
    if dt_ms <= 0 or not torch.isfinite(vp).all() or (vp <= 0).any():
        raise ValueError('Need finite positive velocities and sampling')
    if not torch.isfinite(interval_ms).all() or (dt_ms+interval_ms <= 0).any():
        raise ValueError('Need positive monitor intervals')
    ratio_vp = vp[:, 1:2]/vp[:, :1]
    ratio_dt = 1+interval_ms/dt_ms
    return ratio_vp, ratio_dt, ratio_vp*ratio_dt-1


def _map(shift_ms, dt_ms):
    if shift_ms.ndim != 3 or shift_ms.shape[1] != 1 or dt_ms <= 0:
        raise ValueError('Expected shift [B,1,T] in ms and positive dt_ms')
    positions = torch.arange(shift_ms.shape[-1], device=shift_ms.device, dtype=shift_ms.dtype)
    positions = positions[None, None]+shift_ms/dt_ms
    if not torch.isfinite(positions).all() or (positions.diff(dim=-1) <= 0).any():
        raise ValueError('Time map must be finite and strictly increasing')
    return positions


def deposit_interfaces(reflectivity, shift_ms, dt_ms):
    """Conservative linear deposition of upper-sample interface amplitudes.

    Positive S delays events. Interior interface amplitude sums are preserved;
    interfaces outside the finite record are discarded, never wrapped/clamped.
    """
    positions = _map(shift_ms, dt_ms).expand_as(reflectivity)
    left = positions.floor().long()
    fraction = positions-left
    result = torch.zeros_like(reflectivity)
    for index, weight in ((left, 1-fraction), (left+1, fraction)):
        valid = (index >= 0) & (index < reflectivity.shape[-1])
        result.scatter_add_(-1, index.clamp(0, reflectivity.shape[-1]-1), reflectivity*weight*valid)
    return result


def warp_to_monitor(signal, shift_ms, dt_ms, padding=0):
    """Evaluate signal(F^-1(t_monitor)); gradients pass through inverse map."""
    if padding:
        values, valid = warp_to_monitor(F.pad(signal, (padding, padding)),
            F.pad(shift_ms, (padding, padding), mode='replicate'), dt_ms)
        return values[..., padding:-padding], valid[..., padding:-padding]
    positions = _map(shift_ms, dt_ms).contiguous()
    query = torch.arange(signal.shape[-1], device=signal.device, dtype=signal.dtype)[None, None]
    query = query.expand_as(positions).contiguous()
    right = torch.searchsorted(positions.detach(), query).clamp(1, signal.shape[-1]-1)
    left = right-1
    x0, x1 = positions.gather(-1, left), positions.gather(-1, right)
    fraction = (query-x0)/(x1-x0)
    left, right = left.expand_as(signal), right.expand_as(signal)
    values = signal.gather(-1, left)*(1-fraction)+signal.gather(-1, right)*fraction
    valid = (query >= positions[..., :1]) & (query <= positions[..., -1:])
    return torch.where(valid, values, 0), valid


def align_monitor_to_base(signal, shift_ms, dt_ms, padding=0):
    """Evaluate observed monitor(F(t_base)); no second shift of reconstruction."""
    if padding:
        values, valid = align_monitor_to_base(F.pad(signal, (padding, padding)),
            F.pad(shift_ms, (padding, padding), mode='replicate'), dt_ms)
        return values[..., padding:-padding], valid[..., padding:-padding]
    positions = _map(shift_ms, dt_ms)
    left = positions.floor().long()
    fraction = positions-left
    valid = (positions >= 0) & (positions <= signal.shape[-1]-1)
    a = signal.gather(-1, left.clamp(0, signal.shape[-1]-1).expand_as(signal))
    b = signal.gather(-1, (left+1).clamp(0, signal.shape[-1]-1).expand_as(signal))
    return torch.where(valid, a*(1-fraction)+b*fraction, 0), valid


def dilate(mask, radius):
    return F.max_pool1d(mask.float(), 2*radius+1, stride=1, padding=radius) > 0


def erode(mask, radius):
    # Explicit zero context outside the record, including when radius=0.
    return F.avg_pool1d(F.pad(mask.float(), (radius, radius)), 2*radius+1, stride=1) >= 1-1e-7


def fixed_masks(batch, kernel_size, max_shift_ms, dt_ms, boundary_mode='valid'):
    """Target masks never depend on predicted shifts (no coverage escape route)."""
    roi = batch['seismic_mask'].bool()
    context = batch.get('seismic_context_mask', roi).bool()
    if not context.all():
        raise ValueError('Native registration requires continuous full trace context; re-export without temporal filtering')
    margin = int(math.ceil(max_shift_ms/dt_ms))+2
    if boundary_mode == 'zero_padding':
        # Conditional on zero external context, every original ROI sample has
        # numerical support. Padded values themselves are never observations.
        return torch.cat((roi[:, :1], dilate(roi[:, :1], margin)), dim=1) & context
    if boundary_mode != 'valid':
        raise ValueError('boundary_mode must be valid or zero_padding')
    base = seismic_valid_mask(context[:, :1], kernel_size) & roi[:, :1]
    native = erode(context[:, 1:], kernel_size//2+margin) & dilate(roi[:, :1], margin)
    return torch.cat((base, native), dim=1)


def registered_forward(output, batch, dt_ms, max_shift_ms):
    vp, wavelet = output['vp'], output['wavelet']
    shift = output.get('time_shift_ms')
    if shift is None:
        shift = interval_to_shift(output['time_shift_interval_ms'])
    rc = F.pad((5/8)*(vp[..., 1:]-vp[..., :-1])/vp[..., :-1], (0, 1))
    mode = output.get('boundary_mode', 'valid')
    padding = boundary_padding(wavelet.shape[-1], max_shift_ms, dt_ms) if mode == 'zero_padding' else 0
    if padding:
        # Keep transported interfaces outside the original window until AFTER
        # convolution: their wavelet lobes can still reach original samples.
        padded_rc = F.pad(rc, (padding, padding))
        padded_shift = F.pad(shift, (padding, padding), mode='replicate')
        base = convolve_same(padded_rc[:, :1], wavelet)[..., padding:-padding]
        monitor = convolve_same(deposit_interfaces(padded_rc[:, 1:], padded_shift, dt_ms), wavelet)[..., padding:-padding]
    else:
        base = convolve_same(rc[:, :1], wavelet)
        monitor = convolve_same(deposit_interfaces(rc[:, 1:], shift, dt_ms), wavelet)
    valid = fixed_masks(batch, wavelet.shape[-1], max_shift_ms, dt_ms, mode)
    window_valid = batch.get('seismic_context_mask', batch['seismic_mask']).bool() if padding else valid
    aligned, aligned_valid = align_monitor_to_base(batch['seismic'][:, 1:], shift, dt_ms, padding)
    return dict(seismic=torch.cat((base, monitor), dim=1), valid=valid, base=base,
                shift=shift, aligned_monitor=aligned, aligned_valid=aligned_valid,
                reflectivity=rc, window_valid=window_valid, padding_samples=padding)


def local_correlation_error(pred, target, mask, window=9):
    """Signed local NCC, no squared-correlation polarity ambiguity.

    Only complete windows with observed/predicted energy are scored. Low
    predicted energy is penalized, not excluded. Window is an odd sample count.
    """
    if window < 3 or window % 2 != 1:
        raise ValueError('NCC window must be odd and at least three')
    p, t = torch.where(mask, pred, 0), torch.where(mask, target, 0)
    mean = lambda x: F.avg_pool1d(x, window, stride=1, padding=window//2)
    mp, mt = mean(p), mean(t)
    cov = mean(p*t)-mp*mt
    vp = (mean(p.square())-mp.square()).clamp_min(0)
    vt = (mean(t.square())-mt.square()).clamp_min(0)
    valid = erode(mask, window//2) & (vt > 1e-10)
    if not valid.any():
        return p.sum()*0
    corr = (cov/(vp.clamp_min(1e-10)*vt.clamp_min(1e-10)).sqrt()).clamp(-1, 1)
    return (1-corr[valid]).mean()


def registered_physics_terms(output, batch, dt_ms, seismic_scale, kind='mae', cosine_weight=.01,
                             difference_scale=None, options=None):
    from .losses import masked_error, cosine_distance
    options = options or {}
    state = registered_forward(output, batch, dt_ms, options.get('max_shift_ms', 12.))
    seismic, valid = state['seismic'], state['valid']
    if not all(valid[:, c].any() for c in range(2)):
        raise ValueError('No fixed native seismic support; export a longer time window')
    terms, diagnostic = {}, {}
    for c in range(2):
        p, t, m = seismic[:, c:c+1], batch['seismic'][:, c:c+1], valid[:, c:c+1]
        cosine = cosine_distance(p, t, m)
        terms[f'L{c+3}'] = masked_error(p/seismic_scale, t/seismic_scale, m, kind)+cosine_weight*cosine
        diagnostic[f'cosine_{c+1}'] = cosine
        diagnostic[f'seismic_mae_{c+1}'] = masked_error(p, t, m)
        diagnostic[f'seismic_valid_fraction_{c+1}'] = m.float().mean()
    amplitude = output['amplitude']
    frequency = torch.linspace(0, 1, amplitude.shape[-1], device=amplitude.device)
    terms['L5'] = (amplitude*frequency).sum()/amplitude.sum().clamp_min(1e-8)
    ratio_vp, ratio_dt, residual = physical_residual(output['vp'], output['time_shift_interval_ms'], dt_ms)
    mask = batch['seismic_mask'].all(dim=1, keepdim=True).clone()
    mask[..., -1] = False  # no following interface/interval
    terms['L6'] = masked_error(residual, torch.zeros_like(residual), mask, kind)
    if difference_scale is not None:
        p, t = seismic[:, 1:]-seismic[:, :1], batch['seismic'][:, 1:]-batch['seismic'][:, :1]
        m = valid.all(dim=1, keepdim=True)
        terms['L7'] = masked_error(p/difference_scale, t/difference_scale, m, kind)
        diagnostic['seismic_mae_difference'] = masked_error(p, t, m)
        diagnostic['cosine_difference'] = cosine_distance(p, t, m)
    source = options.get('auxiliary_source', 'observed')
    if source not in ('observed', 'synthetic', 'off'):
        raise ValueError('auxiliary_source must be observed, synthetic or off')
    signal = batch['seismic'][:, :1] if source != 'synthetic' else state['base']
    warped, warp_valid = warp_to_monitor(signal, state['shift'], dt_ms, state['padding_samples'])
    # Fixed support is eroded by the NCC window inside local_correlation_error.
    aux_mask = valid[:, 1:] & warp_valid
    terms['L9'] = (local_correlation_error(warped/seismic_scale, batch['seismic'][:, 1:]/seismic_scale,
        aux_mask, options.get('ncc_window', 9)) if source != 'off' else warped.sum()*0)
    diagnostic['shift_cap_fraction'] = (state['shift'].abs() >= options.get('max_shift_ms', 12.)*.95).float().mean()
    diagnostic['physical_residual_mae'] = masked_error(residual, torch.zeros_like(residual), mask)
    if state['padding_samples']:
        for c, name in enumerate(('base', 'monitor')):
            diagnostic[f'window_seismic_mae_{name}'] = masked_error(
                seismic[:, c:c+1], batch['seismic'][:, c:c+1], state['window_valid'][:, c:c+1])
    state.update(ratio_vp=ratio_vp, ratio_dt=ratio_dt, physical_residual=residual, auxiliary=warped)
    return terms, diagnostic, state
