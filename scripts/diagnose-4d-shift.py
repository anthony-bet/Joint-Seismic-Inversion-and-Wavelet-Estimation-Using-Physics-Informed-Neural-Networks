"""Compare a completed inversion with a cumulative SEG-Y shift reference.

Reference amplitude units/meaning are explicit assumptions, not SEG-Y axis units.
No training/checkpoints or source data are modified. All masks are geometric ROI,
not label masks. Cumulative comparisons reset the datum at each ROI segment top.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import segyio
from scipy.spatial import cKDTree
import yaml


def coordinates(handle, xy_bytes):
    scalar = handle.attributes(segyio.TraceField.SourceGroupScalar)[:].astype(float)
    factor = np.where(scalar < 0, 1/np.maximum(abs(scalar), 1), np.where(scalar == 0, 1, scalar))
    return np.column_stack([handle.attributes(byte)[:]*factor for byte in xy_bytes])


def stats(values, mask):
    a = np.asarray(values)[mask & np.isfinite(values)].astype(float)
    return dict(n=len(a), min=float(a.min()), max=float(a.max()), mean=float(a.mean()),
                rms=float(np.sqrt(np.mean(a*a))), max_abs=float(abs(a).max()),
                p95_abs=float(np.percentile(abs(a), 95)),
                quantiles=dict(zip(('p01', 'p05', 'p50', 'p95', 'p99'),
                                   np.percentile(a, [1, 5, 50, 95, 99]).tolist())))


def scores(estimated, reference, mask):
    m = mask & np.isfinite(estimated) & np.isfinite(reference)
    p, r = estimated[m].astype(float), reference[m].astype(float)
    error = p-r
    sst = np.sum((r-r.mean())**2)
    return dict(n=len(p), mae_ms=float(abs(error).mean()), rmse_ms=float(np.sqrt(np.mean(error**2))),
                bias_ms=float(error.mean()), r2=float(1-np.sum(error**2)/sst) if sst else None,
                pcc=float(np.corrcoef(p, r)[0, 1]) if min(p.std(), r.std()) > 0 else None,
                rms_amplitude_ratio=float(np.linalg.norm(p)/np.linalg.norm(r)) if np.any(r) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prediction', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--section-y', type=float, default=7517385.)
    parser.add_argument('--reference-scale-to-ms', type=float, default=1.)
    parser.add_argument('--original-monitor', help='Optional unregistered monitor for a diagnostic warp check')
    args = parser.parse_args()
    prediction, output = Path(args.prediction), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, output/Path(__file__).name)
    metadata = json.loads((prediction/'metadata.json').read_text(encoding='utf-8'))
    if not metadata['complete']:
        raise ValueError('Require completed inference')
    checkpoint = Path(metadata['checkpoint'])
    selection_path = checkpoint.parent/'test_metrics.json'
    selected_epoch = (json.loads(selection_path.read_text(encoding='utf-8')).get('best_epoch')
                      if checkpoint.name == 'best.ckpt' and selection_path.exists() else None)
    config = yaml.safe_load((checkpoint.parent/'config.yaml').read_text(encoding='utf-8'))
    pair = Path(config['data']['pair'])
    geometry = json.loads((pair/'pair.json').read_text(encoding='utf-8'))
    xy = np.load(prediction/'xy.npy')
    time = np.load(prediction/'time_ms.npy')
    dt = float(time[1]-time[0])
    roi = np.load(pair/'seismic_mask.npy')[:, 0].astype(bool)
    shift = np.load(prediction/'time_shift_interval_ms.npy')[:, 0].astype(float)
    n, t = shift.shape
    source_ids = np.load(prediction/'source_trace_indices.npy')
    print('Reading reference, matching scaled XY and absolute TWT...', flush=True)
    with segyio.open(args.reference, ignore_geometry=True) as handle:
        distance, ids = cKDTree(coordinates(handle, geometry['xy_header_bytes'])).query(xy)
        if distance.max() > config['data'].get('xy_tolerance', 1e-4) or len(np.unique(ids)) != n:
            raise ValueError('Reference does not have a unique matching trace for every prediction')
        indices = np.searchsorted(handle.samples, time)
        if (indices >= len(handle.samples)).any() or not np.allclose(handle.samples[indices], time, rtol=0, atol=1e-6):
            raise ValueError('Reference TWT grid does not contain the prediction samples')
        reference = np.empty_like(shift)
        for i, source in enumerate(ids):
            reference[i] = handle.trace.raw[int(source)][indices]*args.reference_scale_to_ms
        header = bytes(handle.text[0]).decode('ascii', errors='replace')
        report = dict(prediction=str(prediction.resolve()), reference=str(Path(args.reference).resolve()),
            checkpoint=str(checkpoint), checkpoint_epoch=selected_epoch,
            assumptions=dict(reference_quantity='cumulative event shift',
                reference_scale_to_ms=args.reference_scale_to_ms,
                header_declares_amplitude_units=False,
                shift_sign='used as stored; optional warp experiment assesses direction'),
            geometry=dict(traces=n, samples=t, start_twt_ms=float(time[0]), end_twt_ms=float(time[-1]),
                dt_ms=dt, reference_traces=handle.tracecount, reference_samples=len(handle.samples),
                max_xy_distance=float(distance.max()), source_order_same_as_baseline=bool(np.array_equal(ids, source_ids))))
    (output/'reference_text_header.txt').write_text(header, encoding='utf-8')
    # Upper sample k represents interval [t_k,t_(k+1)]. Last interval unknown.
    interval = np.full_like(reference, np.nan)
    interval[:, :-1] = np.diff(reference, axis=1)
    interval_mask = np.zeros_like(roi)
    interval_mask[:, :-1] = roi[:, :-1] & roi[:, 1:]
    # Each segment uses its own datum; never sum across missing/masked samples.
    cumulative, reference_relative = np.full_like(shift, np.nan), np.full_like(reference, np.nan)
    endpoints_prediction, endpoints_reference = [], []
    segment_count = 0
    for i, mask in enumerate(roi):
        edges = np.diff(np.r_[False, mask, False].astype(int))
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if stop-start < 2:
                continue
            segment_count += 1
            cumulative[i, start:stop] = np.r_[0., np.cumsum(shift[i, start:stop-1])]
            reference_relative[i, start:stop] = reference[i, start:stop]-reference[i, start]
            endpoints_prediction.append(cumulative[i, stop-1])
            endpoints_reference.append(reference_relative[i, stop-1])
    report['statistics_ms'] = {
        'reference_as_stored_on_roi': stats(reference, roi),
        'estimated_interval_on_roi': stats(shift, roi),
        'reference_interval_on_common_intervals': stats(interval, interval_mask),
        'estimated_interval_on_common_intervals': stats(shift, interval_mask),
        'reference_cumulative_relative_to_roi_top': stats(reference_relative, roi),
        'estimated_cumulative_relative_to_roi_top': stats(cumulative, roi)}
    report['comparisons'] = dict(interval=scores(shift, interval, interval_mask),
        cumulative_roi_top_zero=scores(cumulative, reference_relative, roi),
        zone_top_to_bottom=scores(np.array(endpoints_prediction), np.array(endpoints_reference),
                                 np.ones(len(endpoints_reference), dtype=bool)))
    report['integration'] = dict(segments=segment_count,
        formula='C[k0]=0; C[k]=sum(estimated_interval[j],j=k0..k-1)',
        datum='ROI segment top, separately per trace; NOT absolute cumulative shift from t=0')
    adjacent = interval_mask[:, :-1]
    np.testing.assert_allclose(np.diff(cumulative, axis=1)[adjacent], shift[:, :-1][adjacent], rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.diff(reference_relative, axis=1)[adjacent], interval[:, :-1][adjacent], rtol=0, atol=1e-12)
    report['checks'] = dict(integration_difference_closure=True,
        reference_interval_domain_min_ms=float((dt+interval[interval_mask]).min()),
        estimated_interval_domain_min_ms=float((dt+shift[interval_mask]).min()))
    exported = prediction/'segy'/'time_shift_interval_ms.sgy'
    if exported.exists():
        with segyio.open(str(exported), ignore_geometry=True) as handle:
            if handle.tracecount != n or not np.array_equal(handle.samples, time):
                raise ValueError('Exported shift SEG-Y grid differs from inference')
            for start in range(0, n, 256):
                stop = min(start+256, n)
                np.testing.assert_array_equal(handle.trace.raw[start:stop],
                    np.where(roi[start:stop], shift[start:stop], 0).astype(np.float32))
        report['checks']['estimated_segy_matches_numpy_exactly'] = True
    limits = config['model']['shift_log_limit']
    report['model'] = dict(shift_bounds_ms=[float(dt*np.expm1(-limits)), float(dt*np.expm1(limits))],
        shift_loss='L6 consistency of predicted log Vp ratio and predicted interval shift',
        shift_reference_was_used_for_training=False,
        no_shift_observation_or_cumulative_shift_loss=True)
    if args.original_monitor:
        report['warp_diagnostic'] = warp_check(args.original_monitor, xy, time, reference, roi,
            np.load(pair/'seismic_monitor.npy', mmap_mode='r')[:, 0], geometry['xy_header_bytes'])
    ys = np.unique(xy[:, 1])
    y = float(ys[np.argmin(abs(ys-args.section_y))])
    section = np.flatnonzero(np.isclose(xy[:, 1], y, rtol=0, atol=1e-4))
    section = section[np.argsort(xy[section, 0])]
    report['section'] = dict(y=y, traces=len(section))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True, constrained_layout=True)
    extent = [float(xy[section, 0].min()), float(xy[section, 0].max()), float(time[-1]), float(time[0])]
    for row, (left, right, mask, label) in enumerate([
        (interval, shift, interval_mask, 'intervalar'),
        (reference_relative, cumulative, roi, 'acumulado relativo ao topo da ROI')]):
        limit = max(float(np.nanmax(abs(a[section][mask[section]]))) for a in (left, right))
        for column, (values, name) in enumerate(((left, 'Referência'), (right, 'Estimativa'))):
            ax = axes[row, column]
            image = ax.imshow(np.where(mask[section], values[section], np.nan).T,
                extent=extent, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit)
            ax.set(title=f'{name}: shift {label}', xlabel='X (m)', ylabel='TWT (ms)')
            fig.colorbar(image, ax=ax, label='Shift (ms)')
    fig.suptitle(f'Y = {y:.0f} m; escalas comuns por linha; referência assumida acumulada em ms')
    fig.savefig(output/'comparison_section.png', dpi=160)
    plt.close(fig)
    section_range = np.where(roi[section], abs(reference_relative[section]), np.nan)
    chosen = int(section[np.nanargmax(np.nanmax(section_range, axis=1))])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, (r, p, m, title) in zip(axes, [
        (interval, shift, interval_mask, 'Shift intervalar'),
        (reference_relative, cumulative, roi, 'Shift acumulado; datum no topo da ROI')]):
        ax.plot(time, np.where(m[chosen], r[chosen], np.nan), label='Referência')
        ax.plot(time, np.where(m[chosen], p[chosen], np.nan), label='Estimado')
        ax.set(title=title, xlabel='TWT (ms)', ylabel='Shift (ms)')
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle(f'Traço pareado {chosen}; X={xy[chosen,0]:.0f} m; Y={y:.0f} m')
    fig.savefig(output/'comparison_trace.png', dpi=160)
    plt.close(fig)
    np.savez_compressed(output/'section_data.npz', xy=xy[section], time_ms=time, roi=roi[section],
        interval_mask=interval_mask[section], reference_as_stored=reference[section],
        reference_interval=interval[section], estimated_interval=shift[section],
        reference_relative=reference_relative[section], estimated_relative=cumulative[section])
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    s = report['statistics_ms']
    segy_status = ('O SEG-Y estimado coincide exatamente com os arrays NumPy nas amostras válidas; '
                   'os zeros externos são placeholders da máscara. A exportação não reduziu amplitudes.'
                   if report['checks'].get('estimated_segy_matches_numpy_exactly') else
                   'A comparação abaixo usa os arrays NumPy; o SEG-Y estimado não foi conferido nesta execução.')
    summary = f'''# Diagnóstico do time shift UNISIM

Comparação dos mesmos {n:,} traços e tempos TWT {time[0]:g}–{time[-1]:g} ms,
com dt={dt:g} ms e máscara da zona de inversão. Coordenadas coincidentes
(distância máxima {distance.max():g}). Usa os arrays do checkpoint selecionado.

{segy_status}

**Convenção adotada para a referência:** deslocamento acumulado de eventos em ms.
O cabeçalho textual não declara a unidade de amplitude nem a proveniência do
campo. O experimento opcional de warping apoia essa interpretação, mas não
estabelece que o arquivo seja o shift exato do modelo sintético. A unidade ms do
eixo TWT, sozinha, não prova a unidade dos valores armazenados.

| Grandeza, em ms | Referência: mínimo / máximo | Estimativa: mínimo / máximo |
| --- | --- | --- |
| Intervalo entre amostras válidas adjacentes | {s['reference_interval_on_common_intervals']['min']:.6f} / {s['reference_interval_on_common_intervals']['max']:.6f} | {s['estimated_interval_on_common_intervals']['min']:.6f} / {s['estimated_interval_on_common_intervals']['max']:.6f} |
| Acumulado relativo ao topo da zona em cada traço | {s['reference_cumulative_relative_to_roi_top']['min']:.6f} / {s['reference_cumulative_relative_to_roi_top']['max']:.6f} | {s['estimated_cumulative_relative_to_roi_top']['min']:.6f} / {s['estimated_cumulative_relative_to_roi_top']['max']:.6f} |

A referência intervalar é `S[k+1]-S[k]`. A estimativa acumulada usa
`C[k0]=0; C[k]=sum(shift_estimado[j], j=k0..k-1)`. A referência acumulada comparada
é `S[k]-S[k0]`, com o mesmo topo `k0` de cada segmento válido. Não se supõe shift
absoluto zero no tempo 1915 ms nem se integra através de amostras inválidas.
A diferenciação das integrais foi verificada numericamente (atol=1e-12).

Os extremos são subestimados e as estimativas são negativas e quase uniformes,
sem reproduzir os trechos positivos da referência. Não é um único fator de
escala: também existem erro de forma e previsão negativa em áreas de shift pequeno.
O RMSE intervalar é {report['comparisons']['interval']['rmse_ms']:.6f} ms e o
RMSE acumulado relativo ao topo é {report['comparisons']['cumulative_roi_top_zero']['rmse_ms']:.6f} ms.

O treino não usou `time_shift.sgy`. L6 penaliza consistência entre Vp e shift
**previstos**, sem deslocamento observado independente. Uma L6 baixa não garante
shift correto. O limite negativo da cabeça é {report['model']['shift_bounds_ms'][0]:.6f} ms,
distante das previsões observadas; os resultados não indicam saturação nesse limite.
O checkpoint analisado é `{checkpoint.name}`; época registrada: {selected_epoch}.

Figuras: [seção Y={y:.0f} m](comparison_section.png) e [exemplo de traço](comparison_trace.png).
Números completos, hipóteses e diagnóstico de warping: [report.json](report.json).
O teste de warping usa um subconjunto sistemático, interpolação linear e compara
`monitor_original(t + a*S(t))` com o monitor registrado. Avalia `a=0,±1,±2`;
não substitui a descrição do registro original e não gera labels para treino.

Nenhum modelo, checkpoint, configuração de treino ou dado original foi alterado.
'''
    (output/'report.md').write_text(summary, encoding='utf-8')
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


def warp_check(original, xy, time, reference, roi, registered, xy_bytes):
    """Check candidate event-shift conventions against the supplied registered monitor.

    Diagnostic interpolation only; no inferred registration/provenance guarantee.
    Metrics exclude out-of-range coordinates and compare the same target samples
    within each candidate. Coverage is reported so differing supports are visible.
    """
    subset = np.arange(0, len(xy), max(1, len(xy)//512))
    result = dict(interpolation='linear, no extrapolation', subset_traces=len(subset),
                  interpretation='empirical direction/scale check; not proof of reference provenance')
    with segyio.open(str(original), ignore_geometry=True) as handle:
        distances, ids = cKDTree(coordinates(handle, xy_bytes)).query(xy[subset])
        if distances.max() > 1e-4:
            raise ValueError('Original monitor does not match XY')
        original_time = np.asarray(handle.samples)
        traces = [handle.trace.raw[int(i)].copy() for i in ids]
    for scale in (0., 1., -1., 2., -2.):
        error, energy = [], []
        for i, trace in zip(subset, traces):
            coordinates_ms = time+scale*reference[i]
            mask = roi[i] & (coordinates_ms >= original_time[0]) & (coordinates_ms <= original_time[-1])
            warped = np.interp(coordinates_ms[mask], original_time, trace)
            target = registered[i, mask]
            error.extend(warped-target)
            energy.extend(target)
        error, energy = np.array(error), np.array(energy)
        result[str(scale)] = dict(samples=len(error), rmse=float(np.sqrt(np.mean(error**2))),
            mae=float(abs(error).mean()), relative_l2=float(np.linalg.norm(error)/np.linalg.norm(energy)),
            formula=f'monitor_original(t + ({scale:g}) * reference(t))')
    return result


if __name__ == '__main__':
    main()
