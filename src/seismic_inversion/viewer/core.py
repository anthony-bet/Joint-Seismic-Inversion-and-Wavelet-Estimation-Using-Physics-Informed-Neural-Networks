"""SEG-Y/CPS-3/LAS preparation, independent of the desktop UI.

Axes: trace, channel=1, time. Time is milliseconds; XY retain source units.
No amplitude normalization or automatic well tie is applied.
"""
from pathlib import Path
import json
import shlex
import numpy as np
import segyio
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree


def automatic_well_split(keys, amounts, mode='percent', seed=42):
    """Whole-well random assignment, stable to table order, with three groups.

    Percentages use largest remainders, then repair empty groups by moving a
    well from the group most above its quota. At least one well per split.
    amounts order: train, val, test. No spatial generalization is implied.
    """
    keys = [str(key).casefold() for key in keys]
    n = len(keys)
    if n < 3:
        raise ValueError('O split exige pelo menos três poços não ignorados.')
    if len(set(keys)) != n:
        raise ValueError('Há arquivos de poço duplicados na seleção.')
    values = np.asarray(amounts, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Informe valores positivos para treino, validação e teste.')
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('A semente deve ser um inteiro não negativo.')
    if mode == 'percent':
        if not np.isclose(values.sum(), 100, rtol=0, atol=1e-8):
            raise ValueError('As porcentagens devem somar 100%.')
        quotas = n * values / 100
        counts = np.floor(quotas).astype(int)
        priority = np.argsort(-(quotas - counts), kind='stable')
        counts[priority[:n - counts.sum()]] += 1
        for target in np.flatnonzero(counts == 0):
            excess = np.where(counts > 1, counts - quotas, -np.inf)
            donor = int(np.argmax(excess))
            counts[donor] -= 1
            counts[target] += 1
    elif mode == 'count':
        if not np.equal(values, np.floor(values)).all() or values.sum() != n:
            raise ValueError(f'As quantidades devem ser inteiras e somar {n} poços não ignorados.')
        counts = values.astype(int)
    else:
        raise ValueError('Modo de split desconhecido.')
    order = np.array(sorted(range(n), key=lambda index: keys[index]))
    shuffled = np.random.default_rng(seed).permutation(order)
    result = np.empty(n, dtype=object)
    start = 0
    for split, count in zip(('train', 'val', 'test'), counts):
        result[shuffled[start:start + count]] = split
        start += count
    return result.tolist()


def read_well_positions(path):
    """Read Petrel well-head ASCII using named Surface X/Y columns.

    Names are case-insensitive. Quoted names, empty fields and whitespace in
    other columns are preserved by shlex. No CRS/unit conversion is applied.
    """
    lines = Path(path).read_text(encoding='utf-8-sig').splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip().upper() == 'BEGIN HEADER')
        end = next(i for i in range(start + 1, len(lines)) if lines[i].strip().upper() == 'END HEADER')
        columns = [line.strip().casefold() for line in lines[start + 1:end] if line.strip()]
        indices = [columns.index(name) for name in ('name', 'surface x', 'surface y')]
    except (StopIteration, ValueError) as exc:
        raise ValueError('Arquivo Petrel deve ter BEGIN/END HEADER e colunas Name, Surface X, Surface Y.') from exc
    positions = {}
    for number, line in enumerate(lines[end + 1:], end + 2):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        try:
            fields = shlex.split(line, comments=False)
            if len(fields) != len(columns):
                raise ValueError('Número de campos diferente do header')
            name = fields[indices[0]].strip().casefold()
            xy = tuple(float(fields[i]) for i in indices[1:])
            if not name or not np.isfinite(xy).all() or any(v in (-999, -999.25) or abs(v) >= 1e20 for v in xy):
                raise ValueError('Nome ou coordenadas inválidos/nulos')
            if name in positions:
                raise ValueError(f'Nome de poço duplicado: {fields[indices[0]]}')
        except (ValueError, IndexError) as exc:
            raise ValueError(f'Arquivo de posições, linha {number}: {exc}') from exc
        positions[name] = xy
    if not positions:
        raise ValueError('Arquivo de posições sem poços.')
    return positions


def position_for_well(positions, las, path):
    """Match WELL header first, then the LAS filename; no fuzzy matching."""
    header = las.well.get('WELL')
    names = [str(header.value).strip() if header is not None else '', Path(path).stem]
    return next((positions[name.casefold()] for name in names if name.casefold() in positions), None)


def well_xy(las):
    """Only explicit projected-coordinate mnemonics; never infer from LOC."""
    pairs = [('X', 'Y'), ('XCOORD', 'YCOORD'), ('EASTING', 'NORTHING'), ('XWELL', 'YWELL')]
    for xkey, ykey in pairs:
        if xkey in las.well and ykey in las.well:
            try:
                xy = float(las.well[xkey].value), float(las.well[ykey].value)
                null = las.well.get('NULL')
                null_value = float(null.value) if null is not None else -999.25
                if np.isfinite(xy).all() and not any(v in (null_value, -999, -999.25) or abs(v) >= 1e20 for v in xy):
                    return xy
            except (TypeError, ValueError):
                pass
    return None


def curve_key(las, name):
    matches = [key for key in las.keys() if key.casefold() == name.casefold()]
    if len(matches) != 1:
        raise ValueError(f'Curva LAS ausente ou ambígua: {name}')
    return matches[0]


def read_surface(path, xy):
    """Read Petrel CPS-3, whose rows run from maximum to minimum Y.

    Linear interpolation has no extrapolation and preserves null holes.
    """
    lines = Path(path).read_text().splitlines()
    def values(key):
        return next(line.split()[1:] for line in lines if line.startswith(key))
    limits = list(map(float, values('FSLIMI')))
    ny, nx = map(int, values('FSNROW'))
    start = next(i for i, line in enumerate(lines) if line.startswith('->')) + 1
    z = np.fromstring(' '.join(lines[start:]), sep=' ')
    if z.size != nx * ny:
        raise ValueError('Número de valores CPS-3 incompatível com FSNROW.')
    null = float(values('FSASCI')[-1])
    z[np.isclose(z, null)] = np.nan
    z = z.reshape(nx, ny)[:, ::-1]
    x = np.linspace(limits[0], limits[1], nx)
    y = np.linspace(limits[2], limits[3], ny)
    # Exact grid nodes must not be contaminated by an adjacent null.
    interpolator = RegularGridInterpolator((x, y), z, bounds_error=False, fill_value=np.nan)
    result = interpolator(xy)
    ix = np.rint((xy[:, 0] - x[0]) / (x[1] - x[0])).astype(int)
    iy = np.rint((xy[:, 1] - y[0]) / (y[1] - y[0])).astype(int)
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    nodes = np.flatnonzero(valid)
    exact = np.isclose(xy[nodes, 0], x[ix[nodes]], rtol=0, atol=1e-3) & np.isclose(xy[nodes, 1], y[iy[nodes]], rtol=0, atol=1e-3)
    nodes = nodes[exact]
    result[nodes] = z[ix[nodes], iy[nodes]]
    return result


def interval_mask(time, top, base):
    top, base = np.asarray(top), np.asarray(base)
    return (np.isfinite(top) & np.isfinite(base) & (base >= top))[..., None] & (time >= top[..., None]) & (time <= base[..., None])


class Survey:
    """Keep only geometry and surfaces in RAM; amplitudes are read on demand."""
    def __init__(self, path, top, base, xbyte=73, ybyte=77):
        self.path, self.top_path, self.base_path = map(Path, (path, top, base))
        self.xbyte, self.ybyte = xbyte, ybyte
        with self.open() as f:
            scalar = f.attributes(segyio.TraceField.SourceGroupScalar)[:].astype(float)
            factor = np.where(scalar < 0, 1 / np.maximum(abs(scalar), 1), np.where(scalar == 0, 1, scalar))
            self.xy = np.column_stack([f.attributes(b)[:] * factor for b in (xbyte, ybyte)])
            self.time = np.asarray(f.samples, dtype=float)
            self.n = f.tracecount
            delays = f.attributes(segyio.TraceField.DelayRecordingTime)[:]
            intervals = f.attributes(segyio.TraceField.TRACE_SAMPLE_INTERVAL)[:]
            if np.unique(delays).size > 1 or np.unique(intervals).size > 1:
                raise ValueError('Traços com origens ou amostragens de tempo diferentes.')
            self.coordinate_units = np.unique(f.attributes(segyio.TraceField.CoordinateUnits)[:]).tolist()
        if not np.isfinite(self.xy).all() or np.unique(self.xy, axis=0).shape[0] != self.n:
            raise ValueError('X/Y inválidos ou repetidos: selecione outros bytes de coordenadas.')
        if len(self.time) < 2 or not np.all(np.diff(self.time) > 0):
            raise ValueError('Eixo temporal inválido.')
        self.top = read_surface(top, self.xy)
        self.base = read_surface(base, self.xy)
        self.covered = np.isfinite(self.top) & np.isfinite(self.base) & (self.base >= self.top)
        self.tree = cKDTree(self.xy)

    def open(self):
        return segyio.open(str(self.path), 'r', ignore_geometry=True)

    def traces(self, indices):
        with self.open() as f:
            return np.array([f.trace[int(i)] for i in indices], dtype=np.float32)

    def time_slice(self, indices, sample):
        """Read one map sample per trace without allocating a full section."""
        with self.open() as f:
            return np.array([f.trace[int(i)][sample] for i in indices], dtype=np.float32)


def resample_log(time, values, target, antialias=False, target_dt_ms=None, return_info=False):
    """Segment-wise linear interpolation, optionally preceded by low-pass.

    Time is in ms. Irregular finite segments are temporarily regularized with
    spacing no larger than their smallest native interval before filtering.
    Cutoff is the destination Nyquist, not the native-log Nyquist.
    """
    time, values, target = np.asarray(time, dtype=float), np.asarray(values, dtype=float), np.asarray(target, dtype=float)
    if time.ndim != 1 or values.shape != time.shape:
        raise ValueError('Tempo e propriedade devem ser vetores do mesmo tamanho.')
    if not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
        raise ValueError('Tempo do LAS deve ser finito e estritamente crescente.')
    result = np.full(len(target), np.nan, dtype=np.float32)
    info = dict(enabled=bool(antialias), cutoff_hz=None, filter='butterworth' if antialias else None,
                order=4 if antialias else None, phase='forward-backward' if antialias else None,
                filtered_segments=0, regularized_segments=0, no_downsampling_segments=0)
    if antialias:
        if target_dt_ms is None:
            if len(target) < 2:
                raise ValueError('Informe target_dt_ms para filtrar uma janela com uma amostra.')
            target_dt_ms = float(np.median(np.diff(target)))
        if not np.isfinite(target_dt_ms) or target_dt_ms <= 0:
            raise ValueError('Amostragem sísmica deve ser positiva e finita.')
        if len(target) > 1 and not np.allclose(np.diff(target), target_dt_ms, rtol=1e-6, atol=1e-8):
            raise ValueError('O eixo sísmico deve ser uniformemente amostrado.')
        info['cutoff_hz'] = 500 / float(target_dt_ms)
    good = np.flatnonzero(np.isfinite(values))
    for segment in np.split(good, np.flatnonzero(np.diff(good) > 1) + 1):
        if len(segment) < 2:
            continue
        inside = (target >= time[segment[0]]) & (target <= time[segment[-1]])
        if not inside.any():
            continue
        segment_time, segment_values = time[segment], values[segment]
        if antialias:
            from scipy.signal import butter, sosfiltfilt
            intervals = np.diff(segment_time)
            dt = float(intervals.min())
            if dt >= target_dt_ms * (1 - 1e-6):
                # There is no downsampling and the requested cutoff is at/above
                # the segment's Nyquist: a digital low-pass cannot be designed.
                info['no_downsampling_segments'] += 1
            else:
                if not np.allclose(intervals, np.median(intervals), rtol=1e-4, atol=1e-8):
                    size = int(np.ceil((segment_time[-1] - segment_time[0]) / dt)) + 1
                    if size > 2_000_000:
                        raise ValueError('Grade auxiliar do LAS excede 2 milhões de amostras; confira os tempos.')
                    regular_time = np.linspace(segment_time[0], segment_time[-1], size)
                    segment_values = np.interp(regular_time, segment_time, segment_values)
                    segment_time = regular_time
                    info['regularized_segments'] += 1
                dt = float(segment_time[1] - segment_time[0])
                sos = butter(4, info['cutoff_hz'], btype='lowpass', fs=1000 / dt, output='sos')
                # Explicitly preserve SciPy's default odd-extension length;
                # never silently bypass filtering for a short finite segment.
                padlen = 3 * (2 * len(sos) + 1)
                if len(segment_values) <= padlen + 1:
                    raise ValueError(f'Trecho LAS curto para o passa-baixo: requer mais de {padlen + 1} amostras uniformes.')
                segment_values = sosfiltfilt(sos, segment_values, padtype='odd', padlen=padlen)
                info['filtered_segments'] += 1
        result[inside] = np.interp(target[inside], segment_time, segment_values)
    return (result, info) if return_info else result


def select_export_samples(survey, spatial=True, temporal=True, time_range_ms=None):
    """Shared trace/time selection for preview and export, without amplitudes."""
    ids = np.flatnonzero(survey.covered) if spatial else np.arange(survey.n)
    if not len(ids):
        raise ValueError('Nenhum traço na seleção.')
    ti = np.arange(len(survey.time))
    if time_range_ms is not None:
        bounds = np.asarray(time_range_ms, dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
            raise ValueError('Faixa de tempo deve ter mínimo e máximo finitos em ordem crescente.')
        ti = ti[(survey.time[ti] >= bounds[0]) & (survey.time[ti] <= bounds[1])]
        if not len(ti):
            raise ValueError('Faixa de tempo não contém amostras da sísmica.')
    if temporal:
        valid = ids[survey.covered[ids]]
        if not len(valid):
            raise ValueError('Nenhum intervalo de horizonte válido.')
        ti = ti[(survey.time[ti] >= survey.top[valid].min()) & (survey.time[ti] <= survey.base[valid].max())]
        if not len(ti):
            raise ValueError('Horizontes não intersectam o tempo da sísmica.')
    return ids, ti


def export_bundle(survey, output, spatial=True, temporal=True, wells=(), seed=42, progress=None, write_segy=False, time_range_ms=None, resample_wells=False, antialias=False, split_metadata=None, _selection=None, _validate_only=False):
    """Write a new directory with optional whole-well train/val/test records.

    Each well: path, x, y, curve, time_curve, time_scale, time_shift_ms,
    value_scale, split, max_distance. XY retain source units. The inclusive
    time_range_ms intersects the horizon window when temporal=True.
    """
    import lasio
    ids, ti = select_export_samples(survey, spatial, temporal, time_range_ms) if _selection is None else _selection
    time = survey.time[ti]
    if write_segy and not np.isclose(time[0], round(time[0]), rtol=0, atol=1e-6):
        raise ValueError('Origem temporal fracionária não representável no header SEG-Y; exporte apenas NumPy.')
    selected_ids = set(ids.tolist())
    labels, assignments, used = [], [], set()
    for well in wells:
        if well['split'] not in ('train', 'val', 'test'):
            raise ValueError('Split de poço inválido.')
        distance, trace = survey.tree.query([well['x'], well['y']])
        if distance > well['max_distance'] or trace not in selected_ids:
            raise ValueError(f"Poço {well['path']} fora da seleção/tolerância XY.")
        if trace in used:
            raise ValueError('Dois poços no mesmo traço: divisão ambígua.')
        used.add(trace)
        las = lasio.read(well['path'])
        property_key = curve_key(las, well['curve'])
        time_key = curve_key(las, well['time_curve'])
        values = np.asarray(las[property_key]) * well.get('value_scale', 1)
        logtime = np.asarray(las[time_key]) * well.get('time_scale', 1) + well.get('time_shift_ms', 0)
        if resample_wells:
            well_time = time
            ip, filter_info = resample_log(logtime, values, time, antialias=antialias,
                                          target_dt_ms=float(survey.time[1] - survey.time[0]), return_info=True)
        else:
            if not np.isfinite(logtime).all() or not np.all(np.diff(logtime) > 0):
                raise ValueError('Tempo do LAS deve ser finito e estritamente crescente.')
            keep = (logtime >= time[0]) & (logtime <= time[-1])
            well_time, ip = logtime[keep], values[keep]
        mask = np.isfinite(ip) & interval_mask(well_time, survey.top[trace], survey.base[trace])
        if not mask.any():
            raise ValueError(f"Poço {well['path']}: nenhuma amostra válida entre horizontes; verifique tempo/tie.")
        labels.append((trace, np.where(mask, ip, 0), mask))
        assignment = dict(well, source_trace=int(trace), distance=float(distance), unit=las.curves[property_key].unit)
        if resample_wells:
            assignment['lowpass'] = filter_info
        if not resample_wells:
            assignment['native_time_ms'] = well_time
        assignments.append(assignment)
    if wells and set(w['split'] for w in wells) != {'train', 'val', 'test'}:
        raise ValueError('A preparação supervisionada exige pelo menos um poço em cada split.')
    if _validate_only:
        return dict(shape=[len(ids), 1, len(ti)], wells=assignments)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        np.save(output / (name + '.npy'), value)
    shape = (len(ids), 1, len(ti))
    seismic = np.lib.format.open_memmap(output / 'seismic.npy', mode='w+', dtype='float32', shape=shape)
    masks = np.lib.format.open_memmap(output / 'seismic_mask.npy', mode='w+', dtype='bool', shape=shape)
    for start in range(0, len(ids), 256):
        batch = ids[start:start + 256]
        mask = interval_mask(time, survey.top[batch], survey.base[batch])
        amplitudes = survey.traces(batch)[:, ti]
        if not np.isfinite(amplitudes).all():
            raise ValueError('Sísmica contém amplitudes não finitas; exportação incompleta.')
        seismic[start:start + len(batch), 0] = np.where(mask, amplitudes, 0) if temporal else amplitudes
        masks[start:start + len(batch), 0] = mask
        if progress:
            progress(start + len(batch), len(ids))
    seismic.flush()
    masks.flush()
    for name, value in dict(time_ms=time, xy=survey.xy[ids], source_trace_indices=ids, top_ms=survey.top[ids], base_ms=survey.base[ids]).items():
        save(name, value)
    if labels:
        local = {int(trace): i for i, trace in enumerate(ids)}
        save('labeled_seismic', np.asarray([seismic[local[int(l[0])]] for l in labels]))
        if resample_wells:
            save('labeled_impedance', np.asarray([l[1][None] for l in labels]))
            save('labeled_mask', np.asarray([l[2][None] for l in labels]))
        else:
            (output / 'native_wells').mkdir()
            for index, (label, assignment) in enumerate(zip(labels, assignments)):
                relative = f'native_wells/well_{index:03d}.npz'
                np.savez(output / relative, time_ms=assignment.pop('native_time_ms'), values=label[1], mask=label[2])
                assignment['native_file'] = relative
        for split in ('train', 'val', 'test'):
            save(split + '_idxs', np.array([i for i, w in enumerate(assignments) if w['split'] == split], dtype=np.int64))
        # Strict held-out wells: their seismic traces are excluded from unlabeled training.
        heldout = {w['source_trace'] for w in assignments if w['split'] != 'train'}
        save('unlabeled_train_idxs', np.array([i for i, t in enumerate(ids) if t not in heldout], dtype=np.int64))
    if write_segy:
        with survey.open() as source:
            spec = segyio.spec()
            spec.format = source.format
            spec.tracecount = len(ids)
            spec.samples = time
            with segyio.create(str(output / 'seismic.sgy'), spec) as target:
                target.text[0] = source.text[0]
                target.bin = source.bin
                target.bin[segyio.BinField.Samples] = len(time)
                target.bin[segyio.BinField.Traces] = 0
                for i, trace in enumerate(ids):
                    target.header[i] = source.header[int(trace)]
                    target.header[i][segyio.TraceField.DelayRecordingTime] = int(time[0])
                    target.header[i][segyio.TraceField.TRACE_SAMPLE_COUNT] = len(time)
                    target.trace[i] = seismic[i, 0]
    def provenance(path):
        path = Path(path)
        return dict(path=str(path.resolve()), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
    from importlib.metadata import version
    import platform
    metadata = dict(schema_version=1, complete=True, axes=['trace', 'channel', 'time'], time_unit='ms',
                    versions=dict(python=platform.python_version(), **{name: version(name) for name in ('numpy', 'scipy', 'segyio', 'lasio')}),
                    sources=[provenance(p) for p in (survey.path, survey.top_path, survey.base_path)],
                    xy_header_bytes=[survey.xbyte, survey.ybyte], coordinate_unit_codes=survey.coordinate_units,
                    spatial_filter=spatial, temporal_filter=temporal, temporal_policy='common window, zero outside per-trace interval' if temporal else 'original samples',
                    requested_time_range_ms=None if time_range_ms is None else [float(v) for v in time_range_ms],
                    exported_time_range_ms=[float(time[0]), float(time[-1])],
                    normalization=None, seed=seed, split_policy='explicit whole wells; held-out well seismic excluded from unlabeled training',
                    split_generation=split_metadata or dict(strategy='manual'),
                    well_sampling='seismic' if resample_wells else 'native',
                    resampling=dict(enabled=bool(resample_wells), method='linear' if resample_wells else None,
                                    antialias=bool(resample_wells and antialias),
                                    cutoff_hz=500 / float(survey.time[1] - survey.time[0]) if resample_wells and antialias else None),
                    wells=assignments, shape=list(shape), dt_ms=float(np.diff(time)[0]) if len(time)>1 else None,
                    training_integration='Use seismic_inversion.viewer.dataset.PreparedBundle for training-only normalization and train/val/test datasets. Historical training entrypoint is not wired to this loader.')
    for w in metadata['wells']:
        w['source'] = provenance(w['path'])
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    return metadata


class SurveyView:
    """Lazy view in baseline trace order; no amplitude normalization or registration."""
    def __init__(self, pair, mode):
        self.pair, self.mode = pair, mode

    def __getattr__(self, name):
        if name == 'time':
            return self.pair.time
        return getattr(self.pair.baseline, name)

    def traces(self, indices):
        if self.mode == 'baseline':
            return self.pair.baseline.traces(indices)[:, self.pair.baseline_samples]
        monitor = self.pair.monitor.traces(self.pair.monitor_order[np.asarray(indices, dtype=int)])[:, self.pair.monitor_samples]
        return monitor if self.mode == 'monitor' else monitor - self.pair.baseline.traces(indices)[:, self.pair.baseline_samples]

    def time_slice(self, indices, sample):
        if self.mode == 'baseline':
            return self.pair.baseline.time_slice(indices, self.pair.baseline_samples[sample])
        monitor = self.pair.monitor.time_slice(self.pair.monitor_order[np.asarray(indices, dtype=int)], self.pair.monitor_samples[sample])
        return monitor if self.mode == 'monitor' else monitor - self.pair.baseline.time_slice(indices, self.pair.baseline_samples[sample])


class SurveyPair:
    """Crop common absolute times and pair monitor by XY, preserving samples."""
    def __init__(self, baseline, monitor, xy_tolerance=1e-4):
        if baseline.path.resolve() == monitor.path.resolve():
            raise ValueError('Selecione arquivos diferentes para base e monitor.')
        if baseline.n != monitor.n:
            raise ValueError('Base/monitor precisam ter a mesma quantidade de traços.')
        # Match the first common absolute-time sample, without moving events or
        # altering amplitudes. Extents can differ; sampling and grid phase cannot.
        dt = float(baseline.time[1] - baseline.time[0])
        if not np.allclose(np.diff(baseline.time), dt, rtol=0, atol=1e-5) or not np.allclose(
                np.diff(monitor.time), dt, rtol=0, atol=1e-5):
            raise ValueError('A grade temporal é incompatível: os passos base/monitor devem ser iguais e uniformes; não há reamostragem sísmica automática.')
        start = max(float(baseline.time[0]), float(monitor.time[0]))
        stop = min(float(baseline.time[-1]), float(monitor.time[-1]))
        bi = np.flatnonzero((baseline.time >= start - 1e-5) & (baseline.time <= stop + 1e-5))
        mi = np.flatnonzero((monitor.time >= start - 1e-5) & (monitor.time <= stop + 1e-5))
        if len(bi) < 2 or len(mi) < 2:
            raise ValueError('Base/monitor não têm pelo menos duas amostras na faixa temporal comum.')
        if len(bi) != len(mi) or not np.allclose(baseline.time[bi], monitor.time[mi], rtol=0, atol=1e-5):
            raise ValueError('A grade temporal é incompatível: os tempos não coincidem na faixa comum; não é aplicado deslocamento fracionário.')
        self.baseline_samples, self.monitor_samples = bi, mi
        self.time = baseline.time[bi].copy()
        self.time_alignment = dict(method='common_absolute_time_crop', dt_ms=dt,
                                   baseline_original_range_ms=[float(baseline.time[0]), float(baseline.time[-1])],
                                   monitor_original_range_ms=[float(monitor.time[0]), float(monitor.time[-1])],
                                   common_range_ms=[float(self.time[0]), float(self.time[-1])],
                                   baseline_sample_start_stop=[int(bi[0]), int(bi[-1]) + 1],
                                   monitor_sample_start_stop=[int(mi[0]), int(mi[-1]) + 1],
                                   seismic_resampling=False, event_registration=False)
        if baseline.coordinate_units != monitor.coordinate_units:
            raise ValueError('Unidades XY dos headers são diferentes entre base/monitor.')
        distances, order = monitor.tree.query(baseline.xy)
        if np.max(distances) > xy_tolerance or len(np.unique(order)) != baseline.n:
            raise ValueError('As coordenadas base/monitor não correspondem uma a uma.')
        self.baseline, self.monitor = baseline, monitor
        self.monitor_order = order.astype(np.int64)
        self.xy_tolerance = xy_tolerance
        for name in ('top', 'base'):
            if not np.allclose(getattr(baseline, name), getattr(monitor, name)[order],
                               rtol=0, atol=1e-5, equal_nan=True):
                raise ValueError('Use os mesmos horizontes na grade base para os dois levantamentos.')
        self.views = {mode: SurveyView(self, mode) for mode in ('baseline', 'monitor', 'difference')}


def export_pair(pair, output, wells=(), monitor_curve=None, **options):
    """Export two bundles with a shared selection/split and a completion manifest.

    One LAS may contain baseline/monitor Vp curves. Grid validation does not
    establish event registration; that is an upstream prerequisite for inversion.
    """
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Pasta de exportação já existe: {output}')
    options = dict(options)
    progress = options.pop('progress', None)
    ids, ti = select_export_samples(pair.views['baseline'], options.get('spatial', True),
                                    options.get('temporal', True), options.get('time_range_ms'))
    records = [dict(w) for w in wells]
    monitor_records = [dict(w, curve=monitor_curve) for w in records]
    if records and (not monitor_curve or not options.get('resample_wells')):
        raise ValueError('Para labels 4D, selecione a curva Vp monitor e ative reamostragem na grade sísmica.')
    surveys = (pair.baseline, pair.monitor)
    selections = ((ids, pair.baseline_samples[ti]), (pair.monitor_order[ids], pair.monitor_samples[ti]))
    # Validate both label populations before writing either bundle.
    checks = []
    for survey, selection, population in zip(surveys, selections, (records, monitor_records)):
        checked = export_bundle(survey, output, wells=population, _selection=selection,
                                _validate_only=True, **options)
        checks.append(checked)
        for well in checked['wells']:
            unit = str(well['unit']).lower().replace(' ', '')
            if unit not in ('m/s', 'm/sec', 'm.s-1', 'm/s.') or not np.isclose(well.get('value_scale', 1), 1):
                raise ValueError(f'Labels 4D exigem Vp em m/s, sem escala adicional: {well["curve"]} ({well["unit"]}).')
    for base_well, monitor_well in zip(checks[0]['wells'], checks[1]['wells']):
        if pair.monitor_order[base_well['source_trace']] != monitor_well['source_trace']:
            raise ValueError('Poço associado a traços diferentes entre base/monitor; revise XY e tolerância.')
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema_version=2, layout='shared_pair', complete=False,
                    axes=['trace', 'channel', 'time'], time_unit='ms', time_convention='TWT',
                    shape=[len(ids), 1, len(ti)],
                    time_alignment=pair.time_alignment,
                    baseline_source_sample_indices=pair.baseline_samples[ti].tolist(),
                    monitor_source_sample_indices=pair.monitor_samples[ti].tolist(),
                    selection='baseline XY/time; monitor reordered to baseline',
                    registration='grid checked only; viewer does not align events; source registration history unspecified',
                    curves=dict(baseline=records[0]['curve'] if records else None, monitor=monitor_curve))
    def save_manifest():
        (output/'pair.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    save_manifest()
    try:
        # Reuse bundle validation/writing in private temporary directories, then
        # retain each shared array once. No existing export is ever rewritten.
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(prefix='.pair_staging_', dir=output) as temporary:
            staging = Path(temporary)
            if not staging.resolve().is_relative_to(output.resolve()):
                raise ValueError('Staging fora da nova pasta de exportação.')
            metadata = []
            for index, (role, survey, selection, population) in enumerate(zip(
                    ('baseline', 'monitor'), surveys, selections, (records, monitor_records))):
                callback = None if progress is None else lambda current, total, stage=index: progress(stage*total+current, 2*total)
                metadata.append(export_bundle(survey, staging/role, wells=population, _selection=selection,
                                              progress=callback, **options))
            a, b = staging/'baseline', staging/'monitor'
            shared = ('time_ms', 'xy', 'top_ms', 'base_ms', 'seismic_mask',
                      'train_idxs', 'val_idxs', 'test_idxs', 'unlabeled_train_idxs')
            for name in shared:
                if not (a/f'{name}.npy').exists():
                    if (b/f'{name}.npy').exists():
                        raise ValueError(f'Campo compartilhado ausente na base: {name}')
                    continue
                left = right = None
                try:
                    left = np.load(a/f'{name}.npy', mmap_mode='r')
                    right = np.load(b/f'{name}.npy', mmap_mode='r')
                    if left.shape != right.shape or any(not np.array_equal(left[i:i+256], right[i:i+256], equal_nan=True)
                                                         for i in range(0, len(left), 256)):
                        raise ValueError(f'Base/monitor divergem no campo compartilhado: {name}')
                finally:
                    for array in (left, right):
                        if array is not None:
                            array._mmap.close()
                (a/f'{name}.npy').replace(output/f'{name}.npy')
            source_indices = np.column_stack([np.load(folder/'source_trace_indices.npy') for folder in (a, b)])
            np.save(output/'source_trace_indices.npy', source_indices)
            for role, folder in (('baseline', a), ('monitor', b)):
                for original, renamed in [('seismic.npy', f'seismic_{role}.npy'),
                                          ('seismic.sgy', f'seismic_{role}.sgy'),
                                          ('labeled_impedance.npy', f'vp_{role}.npy'),
                                          ('labeled_mask.npy', f'vp_mask_{role}.npy')]:
                    if (folder/original).exists():
                        (folder/original).replace(output/renamed)
            shared_wells = []
            local = {int(trace): i for i, trace in enumerate(ids)}
            specific = ('curve', 'unit', 'lowpass', 'distance')
            for base_well, mon_well in zip(metadata[0]['wells'], metadata[1]['wells']):
                well = {k: v for k, v in base_well.items() if k not in (*specific, 'source_trace')}
                well['trace_index'] = local[base_well['source_trace']]
                well['surveys'] = {role: {k: record[k] for k in specific if k in record}
                                   for role, record in (('baseline', base_well), ('monitor', mon_well))}
                shared_wells.append(well)
            common = {k: v for k, v in metadata[0].items() if k not in
                      ('schema_version', 'complete', 'wells', 'sources', 'training_integration')}
            manifest.update(common)
            manifest['wells'] = shared_wells
            manifest['sources'] = dict(baseline=metadata[0]['sources'][0], monitor=metadata[1]['sources'][0],
                                       top=metadata[0]['sources'][1], base=metadata[0]['sources'][2])
            manifest['source_trace_columns'] = ['baseline', 'monitor']
        # Viewer verifies grids, not source event registration or label coordinates.
        # Label coordinates must be declared by the researcher in the experiment YAML.
        import yaml
        snippet = {'data': dict(pair=str(output.resolve()),
                                vp_unit='m/s', time_convention='TWT', event_registration='learned',
                                label_time_coordinate='unspecified',
                                xy_tolerance=pair.xy_tolerance),
                   'sampling': {'dt_ms': float(np.diff(pair.baseline.time)[0])}}
        (output/'training_data.yaml').write_text(yaml.safe_dump(snippet, sort_keys=False), encoding='utf-8')
        manifest['complete'] = True
        save_manifest()
    except Exception as exc:
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        save_manifest()
        raise
    return manifest
