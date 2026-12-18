"""Optional W&B scalars and fixed X-TWT diagnostics; no raw-volume uploads."""
import json
from pathlib import Path
import numpy as np
import torch
from .physics import vp_seismic, seismic_valid_mask
from .shifts import cumulative_time_shift, shift_metadata
from .registration import predict, registered_forward, interval_to_shift, boundary_metadata


def flatten_metrics(values, prefix=''):
    result = {}
    for key, value in values.items():
        name = f'{prefix}/{key}' if prefix else key
        if isinstance(value, dict):
            result.update(flatten_metrics(value, name))
        elif value is not None and isinstance(value, (int, float)) and np.isfinite(value):
            result[name] = value
    return result


def section_indices(xy, max_traces=256, y=None):
    """A real constant-Y section in baseline coordinates, sorted by X.

    Default: median of the most populated Y rows. No lateral interpolation.
    """
    if max_traces < 2:
        raise ValueError('section_max_traces must be at least 2')
    rows, counts = np.unique(xy[:, 1], return_counts=True)
    if y is None:
        candidates = rows[counts == counts.max()]
        selected_y = candidates[len(candidates)//2]
    else:
        selected_y = rows[np.argmin(abs(rows-y))]
    ids = np.flatnonzero(xy[:, 1] == selected_y)
    ids = ids[np.argsort(xy[ids, 0])]
    if len(ids) < 2:
        raise ValueError('Need at least two traces with common Y for an X-TWT section')
    # Keep a contiguous central segment rather than decimating across gaps.
    breaks = np.flatnonzero(np.diff(xy[ids, 0]) > 1.5*np.median(np.diff(xy[ids, 0])))+1
    ids = max(np.split(ids, breaks), key=len)
    if len(ids) < 2:
        raise ValueError('No contiguous X section with at least two traces')
    start = max(0, (len(ids)-max_traces)//2)
    return ids[start:start+max_traces], float(selected_y)


@torch.no_grad()
def render_diagnostics(model, data, output, epoch, max_traces=256, section_y=None, shift_datum_ms=0.):
    """Inference-only figures. No label outside the training split is read here."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    native = getattr(model, 'parameterization', '') == 'base_delta'
    padded = native and getattr(model, 'boundary_mode', 'valid') == 'zero_padding'
    shift_info = shift_metadata(shift_datum_ms, anchored_context=native)
    datum_label = 'âncora no contexto superior' if native else 'datum no topo da ROI'
    ids, y = section_indices(data.surveys[0].xy, max_traces, section_y)
    (output/'section.json').write_text(json.dumps({'trace_indices': ids.tolist(), 'y': y,
        'plane': 'X-TWT at constant Y; no conversion to depth', 'epoch': int(epoch),
        'time_shift': shift_info, 'boundary': boundary_metadata(model),
        'display_window': 'complete viewer window; zero external context assumed' if padded else 'ROI and fixed support'}), encoding='utf-8')
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        wavelet = model.estimate_wavelet()
        predictions, shifts, seismics, observed, masks, valid_masks, aligned = [], [], [], [], [], [], []
        for start in range(0, len(ids), 32):
            items = [data.item(int(i)) for i in ids[start:start+32]]
            inputs = torch.stack([b['input'] for b in items]).to(device)
            mini = {key: torch.stack([b[key] for b in items]).to(device) for key in items[0]}
            out = predict(model, mini, wavelet)
            context = torch.stack([b['seismic_context_mask'] for b in items]).to(device)
            roi = torch.stack([b['seismic_mask'] for b in items]).to(device)
            if native:
                state = registered_forward(out, mini, model.dt_ms, model.max_shift_ms)
                seismic = state['seismic']
                valid_masks.append(state['window_valid'].cpu().numpy())
                aligned.append(torch.where(state['aligned_valid'], state['aligned_monitor'], float('nan')).cpu().numpy())
            else:
                _, seismic = vp_seismic(out['vp'], wavelet['wavelet'])
                valid_masks.append((seismic_valid_mask(context, model.kernel_size) & roi).cpu().numpy())
            predictions.append(out['vp'].cpu().numpy())
            shifts.append(out['time_shift_interval_ms'].cpu().numpy())
            seismics.append(seismic.cpu().numpy())
            observed.append(torch.stack([b['seismic'] for b in items]).numpy())
            masks.append(roi.cpu().numpy())
        vp, shift = np.concatenate(predictions), np.concatenate(shifts)
        est, real, roi, valid = map(np.concatenate, (seismics, observed, masks, valid_masks))
        x, t = data.surveys[0].xy[ids, 0], data.surveys[0].time
        xunit = 'm' if data.surveys[0].metadata.get('coordinate_unit_codes') == [1] else 'unidade de origem'
        display_roi = np.ones_like(roi) if padded else roi
        display_common = display_roi.all(axis=1)

        def panel(ax, values, title, unit, mask, limit=None, positive=False):
            values = np.where(mask, values, np.nan)
            finite = values[np.isfinite(values)]
            if positive:
                lo, hi = limit
                cmap = 'viridis'
            else:
                hi = max(float(np.percentile(abs(finite), 99)) if len(finite) else 0., 1e-8) if limit is None else limit
                lo, cmap = -hi, 'RdBu_r'
            mesh = ax.pcolormesh(x, t, values.T, shading='nearest', cmap=cmap, vmin=lo, vmax=hi, rasterized=True)
            ax.set(title=title, xlabel=f'X ({xunit})', ylabel='TWT (ms)', ylim=(t[-1], t[0]))
            ax.figure.colorbar(mesh, ax=ax, label=unit)

        fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, constrained_layout=True)
        axes = axes.ravel()
        limits = (float(vp[display_roi].min()), float(vp[display_roi].max()))
        vp_titles = ('Vp base (tempo da base)', 'Vp produtor (tempo da base)') if native else ('Vp base', 'Vp monitor')
        for c, title in enumerate(vp_titles):
            panel(axes[c], vp[:, c], title, 'm/s', display_roi[:, c], limits, True)
        common = roi.all(axis=1)
        accumulated = (interval_to_shift(torch.from_numpy(shift[:, 0])).numpy() if native else
                       cumulative_time_shift(shift[:, 0], common, shift_datum_ms))
        panel(axes[2], vp[:, 1]-vp[:, 0], 'Vp monitor − Vp base', 'm/s', display_common)
        panel(axes[3], accumulated, f'Time shift S ({datum_label})', 'ms', display_common)
        for ax in axes[:2]:
            ax.set_xlabel('')
        fig.suptitle(f'Seção X–TWT, Y={y:.2f}; época {epoch}; S inicial={shift_datum_ms:g} ms; {datum_label}')
        fig.savefig(output/'inversion_x_twt.png', dpi=140); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True, constrained_layout=True)
        panel(axes[0], shift[:, 0], 'Delta do time shift δt', 'ms', display_common)
        panel(axes[1], accumulated, f'Time shift S ({datum_label})', 'ms', display_common)
        fig.suptitle(f'Y={y:.2f}; época {epoch}; escalas próprias para δt e S; S inicial={shift_datum_ms:g} ms')
        fig.savefig(output/'time_shifts_x_twt.png', dpi=140); plt.close(fig)
        statistics = dict(datum_ms=float(shift_datum_ms))
        for name, values in (('interval', shift[:, 0][common]), ('cumulative', accumulated[common])):
            statistics.update({f'{name}_min_ms': float(values.min()), f'{name}_max_ms': float(values.max()),
                               f'{name}_mean_ms': float(values.mean()),
                               f'{name}_rms_ms': float(np.sqrt(np.mean(values**2)))})
        (output/'shift_statistics.json').write_text(json.dumps(statistics, indent=2), encoding='utf-8')

        fig, axes = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True)
        for c, title in enumerate(('Base', 'Monitor', 'Monitor − base')):
            p = est[:, c] if c < 2 else est[:, 1]-est[:, 0]
            a = real[:, c] if c < 2 else real[:, 1]-real[:, 0]
            m = valid[:, c] if c < 2 else valid.all(axis=1)
            vals = np.concatenate([a[m], p[m]])
            limit = max(float(np.percentile(abs(vals), 99)) if len(vals) else 0., 1e-8)
            panel(axes[c, 0], a, title+' observada', 'amplitude', m, limit)
            panel(axes[c, 1], p, title+' reconstruída', 'amplitude', m, limit)
            panel(axes[c, 2], p-a, title+' resíduo', 'amplitude', m, limit)
        support_label = 'faixa completa do viewer; contexto externo zero' if padded else 'somente suporte válido da convolução'
        fig.suptitle(f'Sísmicas na mesma seção, Y={y:g}; {support_label}')
        fig.savefig(output/'seismic_x_twt.png', dpi=140); plt.close(fig)

        if native:
            registered = np.concatenate(aligned)[:, 0]
            fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
            aligned_mask = display_common & np.isfinite(registered)
            limit = max(float(np.percentile(abs(real[:, 0][aligned_mask]), 99)), 1e-8)
            for ax, values, title in zip(axes, (real[:, 0], registered, registered-real[:, 0]),
                ('Base observada', 'Monitora observada alinhada à base', 'Diferença 4D após alinhamento')):
                panel(ax, values, title, 'amplitude', aligned_mask, limit)
            fig.suptitle(f'Y={y:g}; mapa aprendido; diferença ainda contém mudanças de amplitude')
            fig.savefig(output/'registration_x_twt.png', dpi=140); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        lag = (np.arange(model.kernel_size)-model.kernel_size//2)*model.dt_ms
        axes[0].plot(lag, wavelet['wavelet'].cpu().numpy().ravel())
        axes[0].set(xlabel='Lag (ms)', ylabel='Amplitude', title='Wavelet estimada compartilhada')
        frequency = np.fft.rfftfreq(model.kernel_size, model.dt_ms/1000)
        axes[1].plot(frequency, wavelet['amplitude'].cpu().numpy().ravel())
        axes[1].set(xlabel='Frequência (Hz)', ylabel='Amplitude espectral', title=f'Fase: {model.phase.item()*180/np.pi:.2f}°')
        fig.savefig(output/'wavelet.png', dpi=140); plt.close(fig)

        # Training well only: test labels stay untouched until final evaluation.
        trace = int(data.splits['train'][0])
        item = data.item(trace, labels=True)
        mini = {key:value[None].to(device) for key,value in item.items()}
        out = predict(model, mini, wavelet)
        if native:
            state = registered_forward(out, mini, model.dt_ms, model.max_shift_ms)
            seismic, mask = state['seismic'], state['window_valid'][0].cpu().numpy()
        else:
            _, seismic = vp_seismic(out['vp'], wavelet['wavelet'])
            mask = seismic_valid_mask(item['seismic_context_mask'][None].to(device), model.kernel_size)[0].cpu().numpy() & item['seismic_mask'].numpy()
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        for c, title in enumerate(('Base', 'Monitor')):
            axes[0, c].plot(t, np.where(mask[c], item['seismic'][c], np.nan), label='Observada')
            axes[0, c].plot(t, np.where(mask[c], seismic[0, c].cpu(), np.nan), label='Reconstruída')
            axes[0, c].set(title=title, xlabel='TWT (ms)', ylabel='Amplitude'); axes[0, c].legend()
            axes[1, c].plot(t, out['vp'][0, c].cpu(), label='Estimado')
            axes[1, c].plot(t, np.where(item['vp_mask'][c], item['vp'][c], np.nan), label='Label de treino')
            axes[1, c].set(xlabel='TWT (ms)', ylabel='Vp (m/s)'); axes[1, c].legend()
        fig.suptitle(f'Traço de treino {trace}; época {epoch}')
        fig.savefig(output/'training_trace.png', dpi=140); plt.close(fig)
        names = ['inversion_x_twt', 'time_shifts_x_twt', 'seismic_x_twt', 'wavelet', 'training_trace']
        if native:
            names.append('registration_x_twt')
        return {name: output/f'{name}.png' for name in names}
    finally:
        model.train(was_training)


class Tracker:
    def __init__(self, config):
        self.config, self.options = config, config.get('wandb', {})
        self.run = None
        self._latest_image_epoch = None
        self._latest_image_paths = None
        self._best_image_cache = None

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        if self.run is not None:
            self.run.finish(exit_code=1 if kind else 0)

    def start(self, directory, name=None):
        if self.run is not None:
            return
        if not self.options.get('enabled', False):
            return
        import wandb
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        # Do not automatically upload raw files, checkpoints, code or full source paths.
        safe_config = {k: self.config[k] for k in ('model', 'sampling', 'wavelet', 'training', 'inference', 'export') if k in self.config}
        safe_config['dataset'] = Path(self.config['data'].get('pair', self.config['data'].get('baseline', ''))).name
        self.run = wandb.init(project=self.options.get('project', '4d-pinn-seismic-inversion'),
            entity=self.options.get('entity'), name=name or self.options.get('name', self.directory.parent.name),
            group=self.options.get('group'),
            dir=str(self.directory), mode=self.options.get('mode', 'online'), config=safe_config,
            save_code=False, settings=wandb.Settings(disable_git=True, disable_code=True, init_timeout=30))
        for pattern in ('train/*', 'validation/*', 'weights/*', 'weighted_losses/*'):
            self.run.define_metric(pattern, step_metric='epoch')
        self.run.define_metric('wavelet/*', step_metric='checkpoint_epoch')
        self.run.define_metric('shift/*', step_metric='checkpoint_epoch')
        self.run.define_metric('validation/selection_loss', summary='min')
        from .best_tracking import define_best_metrics
        define_best_metrics(self.run)
        record = {'id': self.run.id, 'url': self.run.url, 'mode': self.options.get('mode', 'online'),
                  'project': self.run.project, 'entity': self.run.entity}
        (self.directory/'wandb_run.json').write_text(json.dumps(record, indent=2), encoding='utf-8')

    def log_epoch(self, row, validation=None):
        if self.run is None:
            return
        payload = {'epoch': int(row['epoch']), 'global_step': int(row['steps']),
                   'elapsed_s': float(row['elapsed_s']),
                   'validation/selection_loss': float(row['validation_loss'])}
        for key, value in row.items():
            if key in ('epoch', 'steps', 'elapsed_s', 'validation_loss'):
                continue
            if key.startswith('lambda_L'):
                name = 'weights/'+key.removeprefix('lambda_')
            elif key.startswith('weighted_L'):
                name = 'weighted_losses/'+key.removeprefix('weighted_')
            else:
                name = 'train/'+key
            payload[name] = float(value)
        if validation:
            payload.update(flatten_metrics(validation, 'validation'))
        self.run.log(payload)

    def images(self, model, data, epoch, label=None, force=False):
        if self.run is None:
            return
        interval = int(self.options.get('image_every_epochs', 5))
        if not force and epoch != 1 and (interval <= 0 or epoch % interval):
            return
        directory = self.directory/'diagnostics'/(label or f'epoch_{epoch:04d}')
        paths = render_diagnostics(model, data, directory, epoch,
            int(self.options.get('section_max_traces', 256)), self.options.get('section_y'),
            float(self.config.get('inference', {}).get('time_shift_datum_ms', 0.)))
        self._latest_image_epoch, self._latest_image_paths = epoch,paths
        shift_statistics = json.loads((directory/'shift_statistics.json').read_text(encoding='utf-8'))
        import wandb
        self.run.log({'checkpoint_epoch': epoch, **{f'images/{k}': wandb.Image(str(p),
            caption=f'{label or "training"}; checkpoint epoch {epoch}; X-TWT, not depth') for k, p in paths.items()},
            **flatten_metrics(shift_statistics, 'shift'),
            'wavelet/phase_deg': model.phase.item()*180/np.pi,
            'wavelet/gaussian_sigma_bins': (torch.nn.functional.softplus(model.raw_sigma)+.05).item()})

    def best_images(self, model, data, epoch, improved, validation_loss):
        """Log the selected-so-far model every epoch, rendering only on improvement."""
        if self.run is None:
            return
        from .best_tracking import best_media, log_best_media
        if improved:
            if self._latest_image_epoch == epoch:
                paths = self._latest_image_paths
            else:
                directory = self.directory/'diagnostics'/f'best_so_far_{epoch:04d}'
                paths = render_diagnostics(model,data,directory,epoch,
                    int(self.options.get('section_max_traces',256)),self.options.get('section_y'),
                    float(self.config.get('inference',{}).get('time_shift_datum_ms',0.)))
            self._best_image_cache = dict(epoch=int(epoch),paths=paths,media=best_media(paths,epoch))
        if self._best_image_cache is None:
            raise RuntimeError('Best-model images must be initialized by an improved checkpoint')
        cache = self._best_image_cache
        log_best_media(self.run,cache['media'],epoch,cache['epoch'],validation_loss,
                       next(iter(cache['paths'].values())).parent)

    def summary(self, values):
        if self.run is not None:
            self.run.summary.update(values)

    def metrics(self, prefix, values):
        if self.run is not None:
            payload = flatten_metrics(values, prefix)
            self.run.log(payload)
            self.run.summary.update(payload)

    def final(self, model, data, epoch, test_metrics):
        if self.run is not None:
            self.run.log(flatten_metrics(test_metrics, 'test'))
            self.summary({'best_epoch': int(epoch), **flatten_metrics(test_metrics, 'test')})
            self.images(model, data, epoch, label=f'best_epoch_{epoch:04d}', force=True)
