"""Regional native-monitor inference; no labels are read for exported figures."""
from pathlib import Path
import shutil
import numpy as np
import torch
from torch.utils.data import DataLoader
from .registration import predict, registered_forward, physical_residual, warp_to_monitor, boundary_metadata
from .shifts import cumulative_time_shift, shift_metadata


@torch.no_grad()
def infer_native(checkpoint, output, model, saved, data, device, batch_size=32, plots=True):
    from .engine import dump_json, move
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    wavelet = model.estimate_wavelet()
    names = ('vp_base', 'vp_monitor', 'delta_vp', 'time_shift_interval_ms', 'time_shift_ms',
             'ratio_vp', 'ratio_dt', 'physical_residual', 'seismic_base_estimated',
             'seismic_monitor_estimated', 'seismic_monitor_aligned_to_base', 'seismic_base_warped_to_monitor')
    arrays = {name: np.lib.format.open_memmap(output/f'{name}.npy', mode='w+', dtype='float32',
              shape=(data.n, 1, data.samples)) for name in names}
    masks = {name: np.lib.format.open_memmap(output/f'{name}.npy', mode='w+', dtype='bool',
             shape=(data.n, channels, data.samples)) for name, channels in
             (('seismic_valid_mask', 2), ('seismic_roi_valid_mask', 2), ('time_shift_valid_mask', 1), ('aligned_seismic_valid_mask', 1))}
    totals = {name: dict(n=0, absolute=0., squared=0.) for name in ('baseline', 'monitor', 'difference', 'physical')}
    roi_totals = {name: dict(n=0, absolute=0., squared=0.) for name in ('baseline', 'monitor', 'difference')}
    shift_values = dict(interval=[], cumulative=[])
    for batch in DataLoader(data.dataset('all'), batch_size=batch_size, shuffle=False):
        ids = batch['index'].numpy(); batch = move(batch, device)
        out = predict(model, batch, wavelet)
        state = registered_forward(out, batch, model.dt_ms, model.max_shift_ms)
        ratio_vp, ratio_dt, residual = physical_residual(out['vp'], out['time_shift_interval_ms'], model.dt_ms)
        source = (state['base'] if saved['config'].get('registration', {}).get('auxiliary_source') == 'synthetic'
                  else batch['seismic'][:, :1])
        warped, _ = warp_to_monitor(source, out['time_shift_ms'], model.dt_ms, state['padding_samples'])
        values = dict(vp_base=out['vp_base'], vp_monitor=out['vp_monitor'], delta_vp=out['delta_vp'],
            time_shift_interval_ms=out['time_shift_interval_ms'], time_shift_ms=out['time_shift_ms'],
            ratio_vp=ratio_vp, ratio_dt=ratio_dt, physical_residual=residual,
            seismic_base_estimated=state['seismic'][:, :1], seismic_monitor_estimated=state['seismic'][:, 1:],
            seismic_monitor_aligned_to_base=state['aligned_monitor'], seismic_base_warped_to_monitor=warped)
        for name, array in arrays.items():
            array[ids] = values[name].cpu().numpy()
        context = batch['seismic_context_mask'].all(dim=1, keepdim=True).cpu().numpy()
        # Export sums are recomputed from saved float32 intervals, with float64 accumulation.
        arrays['time_shift_ms'][ids] = cumulative_time_shift(arrays['time_shift_interval_ms'][ids], context).astype(np.float32)
        masks['seismic_valid_mask'][ids] = state['window_valid'].cpu().numpy()
        masks['seismic_roi_valid_mask'][ids] = state['valid'].cpu().numpy()
        masks['time_shift_valid_mask'][ids] = context
        masks['aligned_seismic_valid_mask'][ids] = state['aligned_valid'].cpu().numpy()
        for destination, support in ((totals, state['window_valid']), (roi_totals, state['valid'])):
            for c, name in enumerate(('baseline', 'monitor', 'difference')):
                if c < 2:
                    p, t, m = state['seismic'][:, c], batch['seismic'][:, c], support[:, c]
                else:
                    p = state['seismic'][:, 1]-state['seismic'][:, 0]
                    t = batch['seismic'][:, 1]-batch['seismic'][:, 0]
                    m = support.all(dim=1)
                e = (p[m]-t[m]).double(); acc = destination[name]
                acc['n'] += e.numel(); acc['absolute'] += e.abs().sum().item(); acc['squared'] += e.square().sum().item()
        common = batch['seismic_mask'].all(dim=1, keepdim=True).clone(); common[..., -1] = False
        e = residual[common].double(); acc = totals['physical']
        acc['n'] += e.numel(); acc['absolute'] += e.abs().sum().item(); acc['squared'] += e.square().sum().item()
        for name, field in (('interval', out['time_shift_interval_ms']), ('cumulative', out['time_shift_ms'])):
            shift_values[name].append(field[common].cpu().numpy())
    for array in (*arrays.values(), *masks.values()):
        array.flush()
    stats = {}
    for name, fields in shift_values.items():
        v = np.concatenate(fields).astype(np.float64)
        stats[name] = dict(min_ms=float(v.min()), max_ms=float(v.max()), mean_ms=float(v.mean()), rms_ms=float(np.sqrt(np.mean(v*v))))
    metrics = {name: dict(samples=acc['n'], mae=acc['absolute']/acc['n'] if acc['n'] else None,
                         rmse=(acc['squared']/acc['n'])**.5 if acc['n'] else None) for name, acc in totals.items()}
    dump_json(dict(population='all paired traces, inference only', reconstruction={k:v for k,v in metrics.items() if k != 'physical'},
                   reconstruction_roi={name:dict(samples=acc['n'],mae=acc['absolute']/acc['n'] if acc['n'] else None,
                       rmse=(acc['squared']/acc['n'])**.5 if acc['n'] else None) for name,acc in roi_totals.items()},
                   boundary=boundary_metadata(model),
                   evaluation_window='complete original viewer window' if model.padding_samples else 'historical fixed support',
                   physical_residual=metrics['physical'], shift=stats,
                   coverage_fraction={f'seismic_{c+1}': float(np.asarray(masks['seismic_valid_mask'][:, c]).mean()) for c in range(2)}),
              output/'metrics.json')
    for name, values in dict(wavelet=wavelet['wavelet'].cpu().numpy(), amplitude_spectrum=wavelet['amplitude'].cpu().numpy(),
        wavelet_time_ms=(np.arange(model.kernel_size)-model.kernel_size//2)*model.dt_ms,
        frequency_hz=np.fft.rfftfreq(model.kernel_size, model.dt_ms/1000), time_ms=data.surveys[0].time,
        xy=data.surveys[0].xy, source_trace_indices=data.surveys[0].source).items():
        np.save(output/f'{name}.npy', values)
    info = shift_metadata(0., anchored_context=True)
    dump_json(dict(complete=True, axes=['trace','channel','time'], time_unit='ms', time_convention='TWT', vp_unit='m/s',
        all_traces_included=True, checkpoint=str(Path(checkpoint).resolve()), checkpoint_epoch=saved['epoch'],
        time_shift=info, flow='native_registration_v2', label_time_coordinate='baseline', boundary=boundary_metadata(model),
        seismic_validity='complete original viewer window' if model.padding_samples else 'fixed support',
        seismic_roi_mask='seismic_roi_valid_mask.npy; training support, monitor ROI dilated',
        coordinates=dict(vp_base='baseline', vp_monitor='baseline', delta_vp='baseline',
                         seismic_base_estimated='baseline', seismic_monitor_estimated='native_monitor',
                         seismic_monitor_aligned_to_base='baseline', time_shift_ms='baseline'),
        phase_rad=wavelet['phase_rad'].item(), monitor_permutation=data.monitor_order.tolist()), output/'metadata.json')
    if plots:
        from .tracking import render_diagnostics
        options = saved['config'].get('wandb', {})
        paths = render_diagnostics(model, data, output/'diagnostics', saved['epoch'],
            options.get('section_max_traces', 256), options.get('section_y'))
        for name, path in paths.items():
            shutil.copy2(path, output/(dict(inversion_x_twt='sections',time_shifts_x_twt='time_shifts',
                                          seismic_x_twt='seismic').get(name,name)+'.png'))
        shutil.copy2(output/'diagnostics/section.json', output/'section.json')
    # Close mappings before SEG-Y readback and Windows temporary-directory cleanup.
    for array in (*arrays.values(), *masks.values()):
        array._mmap.close()
    if saved['config'].get('export', {}).get('segy', False):
        from .segy_export import export_prediction_segy
        export_prediction_segy(output)
    return output
