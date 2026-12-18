"""Validated, memory-mapped paired viewer exports. TWT ms, Vp m/s.

Seismic-only training excludes the union of held-out well locations in both
surveys. Inference includes every paired trace. No export is modified.
"""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset


def load_array(path, name):
    return np.load(Path(path)/f'{name}.npy', mmap_mode='r', allow_pickle=False)


class Survey:
    def __init__(self, path, dt_ms, label_file='labeled_impedance', role=None):
        self.path = Path(path)
        pair_manifest = (self.path if role else self.path.parent)/'pair.json'
        if pair_manifest.exists() and not json.loads(pair_manifest.read_text(encoding='utf-8')).get('complete'):
            raise ValueError('Incomplete paired viewer export; check pair.json')
        if role:
            if role not in ('baseline', 'monitor'):
                raise ValueError('Unknown paired survey role')
            self.metadata = json.loads(pair_manifest.read_text(encoding='utf-8'))
            if self.metadata.get('layout') != 'shared_pair' or self.metadata.get('schema_version') != 2:
                raise ValueError('Expected shared_pair schema version 2')
        else:
            self.metadata = json.loads((self.path/'metadata.json').read_text(encoding='utf-8'))
        def array(name):
            mapping = {'seismic': f'seismic_{role}', label_file: f'vp_{role}', 'labeled_mask': f'vp_mask_{role}'} if role else {}
            value = load_array(path, mapping.get(name, name))
            if role and name == 'source_trace_indices':
                if value.ndim != 2 or value.shape[1] != 2:
                    raise ValueError('source_trace_indices must have baseline/monitor columns')
                value = value[:, 0 if role == 'baseline' else 1]
            return value
        m = self.metadata
        if not m.get('complete') or m.get('time_unit') != 'ms':
            raise ValueError(f'{path}: require complete viewer export in ms')
        if m.get('well_sampling') != 'seismic':
            raise ValueError(f'{path}: export wells resampled to seismic grid')
        self.seismic = array('seismic')
        self.mask = array('seismic_mask')
        self.time = array('time_ms')
        self.xy = array('xy')
        self.source = array('source_trace_indices')
        n, c, t = self.seismic.shape
        if c != 1 or self.mask.shape != (n, 1, t) or self.time.shape != (t,) or self.xy.shape != (n, 2):
            raise ValueError('Invalid seismic, mask, coordinates or time dimensions')
        if t < 3 or not np.isfinite(self.time).all() or not np.allclose(np.diff(self.time), dt_ms, rtol=0, atol=1e-5):
            raise ValueError('YAML dt_ms disagrees with time_ms.npy')
        if not np.isclose(m.get('dt_ms', dt_ms), dt_ms):
            raise ValueError('YAML dt_ms disagrees with metadata')
        if self.source.shape != (n,) or not np.isfinite(self.xy).all() or len(np.unique(self.source)) != n:
            raise ValueError('Invalid coordinates or duplicate source trace IDs')
        if len(np.unique(self.xy, axis=0)) != n:
            raise ValueError('Duplicate XY coordinates make pairing ambiguous')
        self.wells = m.get('wells', [])
        if role:
            if m.get('source_trace_columns') != ['baseline', 'monitor']:
                raise ValueError('Unknown source trace column order')
            if any(not isinstance(w.get('trace_index'), int) or not 0 <= w['trace_index'] < n for w in self.wells):
                raise ValueError('Invalid common well trace_index')
            self.wells = [dict(w, **w['surveys'][role], source_trace=int(self.source[w['trace_index']])) for w in self.wells]
        self.labels = self.label_mask = None
        if self.wells:
            self.labels = array(label_file)
            self.label_mask = array('labeled_mask')
            if self.labels.shape != (len(self.wells), 1, t) or self.label_mask.shape != self.labels.shape:
                raise ValueError('Vp labels must match well count and seismic grid')
            local = {int(v): i for i, v in enumerate(self.source)}
            self.label_by_trace = {}
            for i, w in enumerate(self.wells):
                unit = str(w.get('unit', '')).lower().replace(' ', '')
                if unit not in ('m/s', 'm/sec', 'm.s-1', 'm/s.'):
                    raise ValueError(f'{path}: curve {w.get("curve")} has unit {w.get("unit")}; export Vp in m/s, not impedance/sonic slowness')
                if not np.isclose(w.get('value_scale', 1), 1):
                    raise ValueError('Vp export value_scale must be 1 for m/s; convert explicitly before export')
                if w.get('split') not in ('train', 'val', 'test') or int(w['source_trace']) not in local:
                    raise ValueError('Invalid well split or source_trace')
                trace = local[int(w['source_trace'])]
                if trace in self.label_by_trace:
                    raise ValueError('Multiple labels on same trace')
                self.label_by_trace[trace] = i
                v = self.labels[i][self.label_mask[i].astype(bool)]
                if not len(v) or not np.isfinite(v).all() or (v <= 0).any():
                    raise ValueError('Valid Vp labels must be finite and positive (m/s)')
            for split in ('train', 'val', 'test'):
                recorded = load_array(path, split+'_idxs')
                expected = np.array([i for i, w in enumerate(self.wells) if w['split'] == split])
                if not np.array_equal(np.sort(recorded), expected):
                    raise ValueError('Split arrays disagree with viewer well metadata')
        else:
            self.label_by_trace = {}


class PairedData:
    def __init__(self, config, normalization=None):
        d = config['data']
        self.native = d.get('event_registration') == 'learned'
        if self.native and d.get('registered') is True:
            raise ValueError('Remove legacy registered: true when registration is learned')
        self.delta_floor = float(config.get('training', {}).get('delta_vp_scale_floor_m_s', 5.))
        if not np.isfinite(self.delta_floor) or self.delta_floor <= 0:
            raise ValueError('delta_vp_scale_floor_m_s must be finite and positive')
        if self.native and d.get('label_time_coordinate') != 'baseline':
            raise ValueError('Learned registration requires explicit label_time_coordinate: baseline')
        if not d.get('pair') and Path(d['baseline']).resolve() == Path(d['monitor']).resolve():
            raise ValueError('Select separate baseline and monitor exports')
        dt = config['sampling']['dt_ms']
        self.difference_floor_fraction = float(config.get('training', {}).get('difference_scale_floor_fraction', .01))
        self.log_ratio_floor = float(config.get('training', {}).get('log_ratio_scale_floor', .005))
        if not np.isfinite(self.log_ratio_floor) or self.log_ratio_floor <= 0:
            raise ValueError('log_ratio_scale_floor must be finite and positive')
        if not np.isfinite(self.difference_floor_fraction) or self.difference_floor_fraction < 0:
            raise ValueError('difference_scale_floor_fraction must be finite and nonnegative')
        if d.get('vp_unit') != 'm/s' or d.get('time_convention') != 'TWT' or (not self.native and d.get('registered') is not True):
            raise ValueError('Explicitly set vp_unit: m/s, time_convention: TWT, registered: true')
        if d.get('pair'):
            if d.get('baseline') or d.get('monitor'):
                raise ValueError('Set data.pair alone, without baseline/monitor paths')
            self.surveys = [Survey(d['pair'], dt, role=role) for role in ('baseline', 'monitor')]
        else:
            self.surveys = [Survey(d[k], dt, d.get('label_file', 'labeled_impedance')) for k in ('baseline', 'monitor')]
        a, b = self.surveys
        if a.time.shape != b.time.shape or not np.allclose(a.time, b.time, rtol=0, atol=1e-5):
            raise ValueError('Baseline and monitor time grids differ')
        if a.seismic.shape != b.seismic.shape:
            raise ValueError('Baseline and monitor trace counts/shapes differ')
        distance, permutation = cKDTree(b.xy).query(a.xy)
        if np.max(distance) > d.get('xy_tolerance', 1e-4) or len(np.unique(permutation)) != len(permutation):
            raise ValueError('Spatial grids cannot be paired one-to-one')
        self.monitor_order = permutation.astype(np.int64)
        self.samples, self.n = len(a.time), len(a.seismic)
        self.labels = [{}, {}]
        assignments = {}
        inverse = np.argsort(self.monitor_order)
        for channel, s in enumerate(self.surveys):
            for trace, label in s.label_by_trace.items():
                canonical = trace if channel == 0 else int(inverse[trace])
                split = s.wells[label]['split']
                if canonical in assignments and assignments[canonical] != split:
                    raise ValueError('Same well location assigned to different splits across surveys')
                assignments[canonical] = split
                self.labels[channel][canonical] = label
        self.splits = {k: np.array(sorted(i for i, v in assignments.items() if v == k), dtype=np.int64)
                       for k in ('train', 'val', 'test')}
        heldout = set(self.splits['val']) | set(self.splits['test'])
        self.train_indices = np.array([i for i in range(self.n) if i not in heldout], dtype=np.int64)
        # Respect any additional filtering in either viewer export, too.
        allowed = set(self.train_indices)
        for channel, s in enumerate(self.surveys):
            p = s.path/'unlabeled_train_idxs.npy'
            if p.exists():
                ids = np.load(p, allow_pickle=False)
                if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any() or (ids >= self.n).any():
                    raise ValueError('Invalid unlabeled_train_idxs')
                allowed &= set(ids if channel == 0 else inverse[ids])
        self.train_indices = np.array(sorted(allowed), dtype=np.int64)
        if not len(self.train_indices):
            raise ValueError('No seismic training traces remain after exclusions')
        self.normalization = normalization if normalization is not None else self.fit_normalization()
        for k in ('seismic_std',):
            if not np.isfinite(self.normalization[k]) or self.normalization[k] <= 0:
                raise ValueError('Invalid normalization')
        if self.native and normalization is not None and 'delta_vp_scale' not in normalization:
            raise ValueError('Checkpoint does not contain native-registration normalization')
        if 'seismic_difference_scale' in self.normalization:
            scale = self.normalization['seismic_difference_scale']
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError('Invalid seismic difference scale')

    def raw(self, index):
        seismic, masks = [], []
        for c, s in enumerate(self.surveys):
            i = index if c == 0 else self.monitor_order[index]
            x = np.asarray(s.seismic[i], dtype=np.float32)
            mask = np.asarray(s.mask[i], dtype=bool)
            if not np.isfinite(x).all():
                raise ValueError('Nonfinite seismic input')
            seismic.append(x)
            masks.append(mask)
        return np.concatenate(seismic), np.concatenate(masks)

    def fit_normalization(self):
        count = total = squares = 0
        difference_count = difference_total = difference_squares = 0
        for i in self.train_indices:
            x, mask = self.raw(i)
            v = x[mask].astype(np.float64)
            count += len(v); total += v.sum(); squares += (v*v).sum()
            common = mask.all(axis=0)
            difference = (x[1].astype(np.float64)-x[0].astype(np.float64))[common]
            difference_count += len(difference)
            difference_total += difference.sum()
            difference_squares += (difference*difference).sum()
        if not count:
            raise ValueError('No valid seismic training samples')
        mean = total/count
        std = max(float(np.sqrt(max(0, squares/count-mean**2))), 1e-8)
        if not difference_count:
            raise ValueError('No common valid training samples for seismic difference normalization')
        difference_mean = difference_total/difference_count
        difference_std = float(np.sqrt(max(0, difference_squares/difference_count-difference_mean**2)))
        difference_floor = max(self.difference_floor_fraction*std, 1e-8)
        difference_scale = max(difference_std, difference_floor)
        centers, scales = [], []
        for channel, s in enumerate(self.surveys):
            values = [np.asarray(s.labels[j])[s.label_mask[j].astype(bool)]
                      for i, j in self.labels[channel].items() if i in set(self.splits['train'])]
            if not values:
                raise ValueError('Each survey needs at least one labeled training well')
            v = np.concatenate(values).astype(np.float64)
            centers.append(float(v.mean()))
            scales.append(max(float(v.std()), float(v.mean())*.01))
        ratios, deltas = [], []
        for i in self.splits['train']:
            if i not in self.labels[0] or i not in self.labels[1]:
                continue
            j0, j1 = self.labels[0][i], self.labels[1][i]
            a, b = self.surveys
            mask = np.asarray(a.label_mask[j0], dtype=bool) & np.asarray(b.label_mask[j1], dtype=bool)
            # Select valid paired labels before logarithms; placeholders may be zero/NaN.
            if not self.native:
                ratios.append(np.log(np.asarray(b.labels[j1])[mask].astype(np.float64))
                              - np.log(np.asarray(a.labels[j0])[mask].astype(np.float64)))
            deltas.append(np.asarray(b.labels[j1])[mask].astype(np.float64)-np.asarray(a.labels[j0])[mask].astype(np.float64))
        q = np.concatenate(ratios) if ratios else np.empty(0)
        qstd = float(q.std()) if len(q) else 0.
        delta = np.concatenate(deltas) if deltas else np.empty(0)
        floor = self.delta_floor
        return {'seismic_mean': float(mean), 'seismic_std': std, 'vp_centers': centers, 'vp_scales': scales,
                'contrast_kind': 'delta_vp' if self.native else 'log_vp_ratio',
                'delta_vp_scale': max(float(delta.std()) if len(delta) else 0., floor),
                'delta_vp_scale_floor': floor, 'delta_vp_samples': len(delta),
                'seismic_difference_mean': float(difference_mean), 'seismic_difference_std': difference_std,
                'seismic_difference_scale': difference_scale, 'seismic_difference_scale_floor': difference_floor,
                'seismic_difference_samples': int(difference_count),
                'log_vp_ratio_samples': len(q), 'log_vp_ratio_mean': float(q.mean()) if len(q) else None,
                'log_vp_ratio_std': qstd, 'log_vp_ratio_scale': max(qstd, self.log_ratio_floor),
                'log_vp_ratio_scale_floor': self.log_ratio_floor}

    def context_mask(self, index, roi_mask):
        """Viewer ROI is not missing data when full trace context was retained."""
        return np.stack([np.ones_like(roi_mask[c]) if s.metadata.get('temporal_filter') is False
                         else roi_mask[c] for c, s in enumerate(self.surveys)])

    def item(self, index, labels=False):
        seismic, mask = self.raw(index)
        context_mask = self.context_mask(index, mask)
        mean, std = self.normalization['seismic_mean'], self.normalization['seismic_std']
        inputs = np.concatenate([(seismic-mean)/std, (seismic[1:]-seismic[:1])/std])
        # Fill missing signal samples consistently, excluding them from all losses.
        input_mask = np.concatenate([context_mask, context_mask.all(axis=0, keepdims=True)])
        if self.native:
            inputs, input_mask = (seismic-mean)/std, context_mask
            if not context_mask.all():
                raise ValueError('Learned registration needs full temporal context; re-export without temporal filtering')
        inputs = np.where(input_mask, inputs, 0).astype(np.float32)
        vp = np.zeros_like(seismic)
        vp_mask = np.zeros_like(mask)
        if labels:
            for channel, s in enumerate(self.surveys):
                j = self.labels[channel].get(int(index))
                if j is not None:
                    vp[channel] = s.labels[j][0]
                    vp_mask[channel] = s.label_mask[j][0].astype(bool)
        result = {k: torch.from_numpy(v.copy()) for k, v in {
            'input': inputs, 'seismic': seismic, 'seismic_mask': mask,
            'seismic_context_mask': context_mask,
            'vp': vp, 'vp_mask': vp_mask}.items()}
        if self.native:
            common = mask.all(axis=0, keepdims=True)
            result['change_mask'] = torch.from_numpy(np.maximum.accumulate(common, axis=-1).copy())
        return result

    def dataset(self, split):
        if split == 'all':
            return PairDataset(self, np.arange(self.n), False)
        if split == 'unlabeled':
            return PairDataset(self, self.train_indices, False)
        return PairDataset(self, self.splits[split], True)


class PairDataset(Dataset):
    def __init__(self, data, indices, labels):
        self.data, self.indices, self.labels = data, indices, labels

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = int(self.indices[i])
        return {**self.data.item(index, self.labels), 'index': torch.tensor(index)}
