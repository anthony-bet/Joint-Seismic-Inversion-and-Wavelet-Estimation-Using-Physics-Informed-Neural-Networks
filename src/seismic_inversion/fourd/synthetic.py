"""Small controlled fixtures, not a UNISIM simulation or independent benchmark."""
import json
from pathlib import Path
import numpy as np
import torch
from .physics import vp_seismic


def make_example(root, samples=181, native=False):
    root = Path(root); root.mkdir(parents=True, exist_ok=False)
    n, dt = 8, 2.
    grid = np.arange(samples)
    vp1 = np.stack([2600 + 150*np.sin(grid/15+i/5) + 40*(grid > samples//2) for i in range(n)])
    vp2 = vp1 + 50*np.exp(-((grid-samples*.6)/15)**2)
    lag = np.arange(-50, 51)*dt/1000
    w0 = (1-2*(np.pi*25*lag)**2)*np.exp(-(np.pi*25*lag)**2)
    # Constant-phase 30 degree wavelet: generate from its analytic signal.
    from scipy.signal import hilbert
    w = np.real(hilbert(w0)*np.exp(1j*np.pi/6))
    w = torch.tensor(w.copy(), dtype=torch.float32)[None, None]
    vp = torch.from_numpy(np.stack([vp1, vp2], axis=1).astype(np.float32))
    _, seismic = vp_seismic(vp, w)
    if native:
        from .registration import registered_forward, interval_to_shift
        interval = dt*(vp[:, :1]/vp[:, 1:]-1)
        interval[..., -1] = 0
        batch = dict(seismic=torch.zeros_like(vp), seismic_mask=torch.ones_like(vp,dtype=torch.bool))
        seismic = registered_forward(dict(vp=vp,wavelet=w,time_shift_interval_ms=interval,
            time_shift_ms=interval_to_shift(interval)), batch, dt, 6.)['seismic']
    seismic = seismic.numpy()
    for channel, name in enumerate(('baseline', 'monitor')):
        path = root/name; path.mkdir()
        # Deliberately shuffle monitor to test spatial rather than row pairing.
        order = np.arange(n) if channel == 0 else np.array([3, 0, 7, 1, 5, 2, 6, 4])
        wells = []
        label_values = []
        for canonical, split in ((0, 'train'), (1, 'train'), (2, 'val'), (3, 'test')):
            local = int(np.flatnonzero(order == canonical)[0])
            wells.append({'source_trace': local, 'split': split, 'curve': 'VP', 'unit': 'm/s',
                          'path': f'controlled_well_{canonical}.las'})
            label_values.append(vp[canonical, channel:channel+1].numpy())
        arrays = dict(seismic=seismic[order, channel:channel+1],
                      seismic_mask=np.ones((n, 1, samples), dtype=bool),
                      time_ms=grid*dt, xy=np.stack([order*25., np.zeros(n)], axis=-1),
                      source_trace_indices=np.arange(n), labeled_impedance=np.stack(label_values),
                      labeled_mask=np.ones((4, 1, samples), dtype=bool))
        arrays['unlabeled_train_idxs'] = np.flatnonzero(~np.isin(order, [2, 3]))
        for split in ('train', 'val', 'test'):
            arrays[split+'_idxs'] = np.array([i for i, v in enumerate(wells) if v['split'] == split])
        for k, v in arrays.items():
            np.save(path/f'{k}.npy', v)
        metadata = dict(complete=True, time_unit='ms', well_sampling='seismic', dt_ms=dt,
                        temporal_filter=False,
                        wells=wells, shape=[n, 1, samples],
                        sources=[{'description': 'controlled common-grid operator fixture, not reservoir data'}])
        (path/'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    np.save(root/'wavelet_reference.npy', w.numpy())
    np.save(root/'shift_reference_interval_ms.npy', dt*(vp[:, :1]/vp[:, 1:]-1).numpy())
    config = {'data': dict(baseline=str((root/'baseline').resolve()), monitor=str((root/'monitor').resolve()),
                         registered=True, vp_unit='m/s', time_convention='TWT'),
            'sampling': {'dt_ms': dt}, 'wavelet': {'duration_s': .2, 'reference_count': 2},
            'model': {'width': 2, 'shift_log_limit': .5},
            'training': dict(criterion='mae', cosine_weight=.01, weights=[1, 1, 1, 1, .01, 1, 1],
                             difference_scale_floor_fraction=.01,
                             epochs=2, max_minutes=1, labeled_batch=2, seismic_batch=3,
                             cpu_threads=1, seed=31, lr=.0003)}
    if native:
        config['data'].pop('registered')
        config['data'].update(event_registration='learned', label_time_coordinate='baseline')
        config['model'].update(parameterization='base_delta')
        config['registration'] = dict(max_shift_ms=6., auxiliary_source='observed', ncc_window=7)
        config['training']['weights'] += [1., .1]
        config['training'].update(validation_delta_vp_weight=1., delta_vp_scale_floor_m_s=5.)
    return config
