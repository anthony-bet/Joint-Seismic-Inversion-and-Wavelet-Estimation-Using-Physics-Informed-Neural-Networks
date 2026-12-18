"""CNN-GRU extension: joint Vp head, independent shift head, reference wavelet head.

CNN-GRU motivation: Alfarraj & AlRegib (2019), Fig. 4. Wavelet spectrum/
constant phase: dissertation sections 4.2-4.4. No dropout or batch statistics:
the fixed reference route is deterministic for fixed weights, also in training.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Inverse4D(nn.Module):
    def __init__(self, samples, dt_ms=2., duration_s=.2, width=8,
                 vp_centers=(3000., 3000.), shift_log_limit=.5,
                 parameterization='independent', max_shift_ms=12., interval_fraction_limit=.25,
                 delta_vp_fraction_limit=.5, boundary_mode='valid', seismic_zero_value=0.):
        super().__init__()
        if samples < 3 or dt_ms <= 0 or duration_s <= 0 or width < 1:
            raise ValueError('Invalid model dimensions/sampling')
        if not 0 < shift_log_limit <= 5:
            raise ValueError('shift_log_limit must be in (0,5] for numerical stability')
        self.samples, self.dt_ms = samples, float(dt_ms)
        self.shift_log_limit = shift_log_limit
        if parameterization not in ('independent', 'base_delta'):
            raise ValueError('Unknown Vp parameterization')
        if not 0 < interval_fraction_limit < 1 or not 0 < delta_vp_fraction_limit < 1 or not max_shift_ms > 0:
            raise ValueError('Need positive shift cap and fractional limits in (0,1)')
        self.parameterization = parameterization
        self.input_channels = 2 if parameterization == 'base_delta' else 3
        self.max_shift_ms = float(max_shift_ms)
        self.interval_fraction_limit = float(interval_fraction_limit)
        self.delta_vp_fraction_limit = float(delta_vp_fraction_limit)
        if boundary_mode not in ('valid', 'zero_padding') or not math.isfinite(seismic_zero_value):
            raise ValueError('Need valid/zero_padding boundary mode and a finite normalized seismic zero')
        if boundary_mode == 'zero_padding' and parameterization != 'base_delta':
            raise ValueError('zero_padding requires the native base_delta flow')
        self.boundary_mode, self.seismic_zero_value = boundary_mode, float(seismic_zero_value)
        # Nearest odd sample count with support spanning approximately duration_s.
        self.kernel_size = 2 * int(round(duration_s / (dt_ms/1000) / 2)) + 1
        from .registration import boundary_padding
        self.padding_samples = boundary_padding(self.kernel_size, self.max_shift_ms, self.dt_ms) if boundary_mode == 'zero_padding' else 0
        if self.kernel_size >= samples and not self.padding_samples:
            raise ValueError('Trace must be longer than the wavelet; export more temporal context')
        self.register_buffer('vp_centers', torch.tensor(vp_centers).float().view(1, 2, 1))
        if (self.vp_centers <= 0).any():
            raise ValueError('vp_centers must be positive')
        self.register_buffer('reference', torch.empty(0, self.input_channels, samples))
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(self.input_channels, width, 5, padding=2*d, dilation=d),
                          nn.GroupNorm(1, width), nn.Tanh()) for d in (1, 3, 6)])
        self.cnn = nn.Sequential(nn.Conv1d(3*width, 2*width, 3, padding=1),
                                 nn.GroupNorm(1, 2*width), nn.Tanh(),
                                 nn.Conv1d(2*width, 2*width, 3, padding=1), nn.Tanh())
        self.gru = nn.GRU(self.input_channels, width, num_layers=3, bidirectional=True, batch_first=True)
        self.property_cnn = nn.Sequential(nn.Conv1d(2*width, width, 3, padding=1), nn.Tanh())
        self.property_gru = nn.GRU(width, width, bidirectional=True, batch_first=True)
        self.vp_head = nn.Linear(2*width, 2)
        self.shift_head = nn.Sequential(nn.Conv1d(2*width, width, 3, padding=1), nn.Tanh(),
                                         nn.Conv1d(width, 1, 1))
        self.wavelet_head = nn.Sequential(nn.Flatten(), nn.Linear(2*width*samples, 128),
                                          nn.Tanh(), nn.Linear(128, self.kernel_size//2+1))
        self.phase = nn.Parameter(torch.zeros(()))  # radians; unknown phase/polarity
        self.raw_sigma = nn.Parameter(torch.zeros(()))
        nn.init.normal_(self.vp_head.weight, std=.01)
        nn.init.zeros_(self.vp_head.bias)
        nn.init.normal_(self.shift_head[-1].weight, std=.01)
        nn.init.zeros_(self.shift_head[-1].bias)

    def set_reference(self, reference):
        if reference.ndim != 3 or reference.shape[1:] != (self.input_channels, self.samples) or not len(reference):
            raise ValueError(f'Nonempty reference must be [R,{self.input_channels},T]')
        if not torch.isfinite(reference).all():
            raise ValueError('Reference must be finite')
        self.reference = reference.detach().clone().to(self.vp_centers.device)

    def encode(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.input_channels, self.samples):
            raise ValueError(f'Expected [B,{self.input_channels},{self.samples}]')
        padding = self.padding_samples
        if padding:
            # Physical amplitude 0 becomes (0-training_mean)/training_std.
            # Padding happens after fitting statistics, for both survey/reference routes.
            x = F.pad(x, (padding, padding), value=self.seismic_zero_value)
        cnn = self.cnn(torch.cat([layer(x) for layer in self.branches], dim=1))
        temporal, _ = self.gru(x.transpose(1, 2))
        features = cnn + temporal.transpose(1, 2)
        return features[..., padding:-padding] if padding else features

    def estimate_wavelet(self):
        if not len(self.reference):
            raise ValueError('Set a fixed training-only reference before model use')
        # Recompute every update, retaining gradients to encoder and spectral head.
        amplitude = F.softplus(self.wavelet_head(self.encode(self.reference))) + 1e-6
        sigma = F.softplus(self.raw_sigma) + .05
        bins = torch.arange(-2, 3, device=amplitude.device, dtype=amplitude.dtype)
        gaussian = torch.exp(-.5 * (bins/sigma)**2)
        gaussian = (gaussian/gaussian.sum()).view(1, 1, 5)
        amplitude = F.conv1d(amplitude[:, None], gaussian, padding=2).mean(0, keepdim=True)
        spectrum = amplitude * torch.exp(1j*self.phase)
        # Real FFT requires real DC; zero mean wavelet removes phase-ambiguous DC.
        spectrum = torch.cat([torch.zeros_like(spectrum[..., :1]), spectrum[..., 1:]], -1)
        wavelet = torch.fft.fftshift(torch.fft.irfft(spectrum, n=self.kernel_size), dim=-1)
        return {'wavelet': wavelet, 'amplitude': torch.cat([
            torch.zeros_like(amplitude[..., :1]), amplitude[..., 1:]], -1), 'phase_rad': self.phase}

    def forward(self, x, wavelet_state=None, change_mask=None):
        features = self.encode(x)
        temporal, _ = self.property_gru(self.property_cnn(features).transpose(1, 2))
        raw_vp = self.vp_head(temporal).transpose(1, 2)
        if self.parameterization == 'base_delta':
            from .registration import interval_to_shift
            support = torch.ones_like(raw_vp[:, :1]) if change_mask is None else change_mask.to(raw_vp.dtype)
            if support.shape != raw_vp[:, :1].shape:
                raise ValueError('change_mask must be [B,1,T]')
            base = (F.softplus(raw_vp[:, :1]+math.log(math.expm1(1.)))+1e-6)*self.vp_centers[:, :1]
            delta = base*self.delta_vp_fraction_limit*torch.tanh(raw_vp[:, 1:])*support
            raw_interval = self.dt_ms*self.interval_fraction_limit*torch.tanh(self.shift_head(features))*support
            integrated = F.pad(raw_interval[..., :-1].double().cumsum(-1), (1, 0))
            bounded = self.max_shift_ms*torch.tanh(integrated/self.max_shift_ms)
            interval = F.pad(bounded.diff(dim=-1).to(raw_vp.dtype), (0, 1))
            state = self.estimate_wavelet() if wavelet_state is None else wavelet_state
            return dict(vp=torch.cat((base, base+delta), dim=1), vp_base=base, vp_monitor=base+delta,
                        delta_vp=delta, time_shift_interval_ms=interval,
                        time_shift_ms=interval_to_shift(interval), boundary_mode=self.boundary_mode, **state)
        vp = (F.softplus(raw_vp + math.log(math.expm1(1.))) + 1e-6)*self.vp_centers
        log_ratio = self.shift_log_limit * torch.tanh(self.shift_head(features))
        shift = self.dt_ms * torch.expm1(log_ratio)
        state = self.estimate_wavelet() if wavelet_state is None else wavelet_state
        return {'vp': vp, 'vp_base': vp[:, :1], 'vp_monitor': vp[:, 1:],
                'time_shift_interval_ms': shift, **state}
