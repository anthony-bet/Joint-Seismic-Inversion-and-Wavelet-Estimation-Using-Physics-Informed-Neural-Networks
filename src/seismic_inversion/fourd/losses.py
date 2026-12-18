"""Separately reduced terms, optional paired log-Vp contrast, explicit scaling."""
import math
import torch
from .physics import vp_seismic, seismic_valid_mask, tau_residual


def masked_error(pred, target, mask, kind='mae'):
    if kind not in ('mae', 'mse'):
        raise ValueError('criterion must be mae or mse')
    valid = mask.bool()
    # Index before arithmetic so invalid label placeholders (including NaN) cannot leak.
    residual = pred[valid] - target[valid]
    if not len(residual):
        return pred.sum()*0
    if not torch.isfinite(residual).all():
        raise ValueError('Nonfinite values at valid loss samples')
    return residual.abs().mean() if kind == 'mae' else residual.square().mean()


def cosine_distance(pred, target, mask):
    """Tracewise 1-cosine, signed and amplitude sensitive only through MAE/MSE.

    Zero observed-energy traces are excluded; zero prediction for a nonzero target
    gives distance 1. Cosine is a waveform similarity proxy, not a phase estimator.
    """
    p = torch.where(mask, pred, 0).flatten(1)
    t = torch.where(mask, target, 0).flatten(1)
    tn = t.square().sum(-1).sqrt()
    valid = tn > 1e-8
    if not valid.any():
        return pred.sum()*0
    norm = p.square().sum(-1).clamp_min(1e-16).sqrt()*tn.clamp_min(1e-8)
    sim = ((p*t).sum(-1)/norm).clamp(-1, 1)
    return (1-sim[valid]).mean()


def supervised_terms(output, batch, scales, kind, log_ratio_scale=None, delta_vp_scale=None):
    terms = {f'L{i+1}': masked_error(output['vp'][:, i:i+1]/scales[i],
            batch['vp'][:, i:i+1]/scales[i], batch['vp_mask'][:, i:i+1], kind)
            for i in range(2)}
    if delta_vp_scale is not None:
        if not math.isfinite(delta_vp_scale) or delta_vp_scale <= 0:
            raise ValueError('Need a positive training-only delta Vp scale')
        mask = batch['vp_mask'].all(dim=1)
        p = (output['vp'][:, 1]-output['vp'][:, 0])[mask]
        y = (batch['vp'][:, 1][mask]-batch['vp'][:, 0][mask])
        terms['L8'] = masked_error(p/delta_vp_scale, y/delta_vp_scale, torch.ones_like(p, dtype=torch.bool), kind)
        return terms
    if log_ratio_scale is not None:
        if not math.isfinite(log_ratio_scale) or log_ratio_scale <= 0:
            raise ValueError('log_ratio_scale must be finite and positive')
        mask = batch['vp_mask'].all(dim=1)
        # Index first: logs of invalid placeholders must not contaminate gradients.
        p0, p1 = output['vp'][:, 0][mask], output['vp'][:, 1][mask]
        y0, y1 = batch['vp'][:, 0][mask], batch['vp'][:, 1][mask]
        if ((p0 <= 0) | (p1 <= 0) | (y0 <= 0) | (y1 <= 0)).any():
            raise ValueError('Paired log-Vp contrast requires positive valid velocities')
        p, y = p1.log()-p0.log(), y1.log()-y0.log()
        terms['L8'] = masked_error(p/log_ratio_scale, y/log_ratio_scale, torch.ones_like(p, dtype=torch.bool), kind)
    return terms


def physics_terms(output, batch, dt_ms, seismic_scale, kind='mae', cosine_weight=.01,
                  difference_scale=None, registration_options=None):
    if registration_options is not None:
        from .registration import registered_physics_terms
        return registered_physics_terms(output, batch, dt_ms, seismic_scale, kind, cosine_weight,
                                        difference_scale, registration_options)
    _, seismic = vp_seismic(output['vp'], output['wavelet'])
    valid = seismic_valid_mask(batch.get('seismic_context_mask', batch['seismic_mask']),
                               output['wavelet'].shape[-1]) & batch['seismic_mask']
    terms, diagnostics = {}, {}
    for i in range(2):
        if not valid[:, i:i+1].any():
            raise ValueError('No fully valid seismic convolution footprint; export more time context')
        p, t, m = seismic[:, i:i+1], batch['seismic'][:, i:i+1], valid[:, i:i+1]
        amplitude_loss = masked_error(p/seismic_scale, t/seismic_scale, m, kind)
        cosine = cosine_distance(p, t, m)
        terms[f'L{i+3}'] = amplitude_loss + cosine_weight*cosine
        diagnostics[f'cosine_{i+1}'] = cosine
        diagnostics[f'seismic_mae_{i+1}'] = masked_error(p, t, m)
    # Optional only for reproduction of older six-weight configurations.
    # New training passes a training-only scale and optimizes this term as L7.
    if difference_scale is not None:
        if not math.isfinite(difference_scale) or difference_scale <= 0:
            raise ValueError('difference_scale must be finite and positive')
        difference_mask = valid.all(dim=1, keepdim=True)
        if not difference_mask.any():
            raise ValueError('No common valid convolution footprint for seismic difference L7')
        predicted_difference = seismic[:, 1:2]-seismic[:, :1]
        observed_difference = batch['seismic'][:, 1:2]-batch['seismic'][:, :1]
        terms['L7'] = masked_error(predicted_difference/difference_scale,
            observed_difference/difference_scale, difference_mask, kind)
        diagnostics['seismic_mae_difference'] = masked_error(
            predicted_difference, observed_difference, difference_mask)
        diagnostics['seismic_rmse_difference'] = masked_error(
            predicted_difference, observed_difference, difference_mask, 'mse').sqrt()
        diagnostics['cosine_difference'] = cosine_distance(
            predicted_difference, observed_difference, difference_mask)
    amp = output['amplitude']
    frequency = torch.linspace(0, 1, amp.shape[-1], device=amp.device)
    terms['L5'] = (amp*frequency).sum()/amp.sum().clamp_min(1e-8)
    tau_vp, tau_shift, residual = tau_residual(output['vp'], output['time_shift_interval_ms'], dt_ms)
    mask = batch['seismic_mask'].all(dim=1, keepdim=True)
    if not mask.any():
        raise ValueError('No common valid samples for L6')
    terms['L6'] = masked_error(residual, torch.zeros_like(residual), mask, kind)
    return terms, diagnostics, {'seismic_estimated': seismic, 'seismic_valid': valid,
                                'tau_vp': tau_vp, 'tau_shift': tau_shift}


def total_loss(terms, weights):
    if len(weights) not in (6, 7, 8, 9) or not all(math.isfinite(w) for w in weights) or min(weights) < 0 or not any(weights):
        raise ValueError('Specify six to nine finite nonnegative weights')
    if len(weights) >= 7 and 'L7' not in terms:
        raise ValueError('L7 requires a training-only seismic difference scale')
    if len(weights) >= 8 and 'L8' not in terms:
        raise ValueError('L8 requires paired Vp training labels and a training-only log-ratio scale')
    if len(weights) == 9 and 'L9' not in terms:
        raise ValueError('L9 requires the learned-registration operator')
    return sum(weights[i]*terms[f'L{i+1}'] for i in range(len(weights)))
