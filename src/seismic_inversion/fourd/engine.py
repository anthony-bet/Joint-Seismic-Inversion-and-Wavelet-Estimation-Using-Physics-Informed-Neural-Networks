"""Train/evaluate/checkpoint/infer 4D models; no legacy training imports."""
import csv
import json
import os
import platform
import random
import time
from pathlib import Path
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from .data import PairedData, PairDataset
from .model import Inverse4D
from .physics import vp_seismic, tau_residual
from .physics import seismic_valid_mask
from .losses import supervised_terms, physics_terms, total_loss, masked_error
from .shifts import cumulative_time_shift, shift_metadata
from .balancing import LossBalancer
from .registration import predict, fixed_masks


def device_for(name):
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    return device


def move(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def atomic_save(state, path):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    os.replace(temporary, path)


def dump_json(value, path):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def eligible_indices(data, kernel_size, registration_options=None):
    """Keep training traces with at least one full valid footprint per survey."""
    ids = []
    kernel = np.ones(kernel_size, dtype=np.int32)
    for i in data.train_indices:
        _, mask = data.raw(i)
        context = data.context_mask(i, mask)
        if registration_options is not None:
            batch = {'seismic_mask': torch.from_numpy(mask[None]),
                     'seismic_context_mask': torch.from_numpy(context[None])}
            valid = fixed_masks(batch, kernel_size, registration_options.get('max_shift_ms', 12.),
                                data.surveys[0].time[1]-data.surveys[0].time[0], registration_options.get('boundary_mode', 'valid'))
            if all(valid[:, c].any() for c in range(2)) and valid.all(dim=1).any():
                ids.append(i)
            continue
        valid = np.pad(context[:, :-1] & context[:, 1:], ((0, 0), (0, 1)))
        if all(np.any((np.convolve(v.astype(np.int32), kernel, mode='same') == kernel_size) & m)
               for v, m in zip(valid, mask)):
            ids.append(i)
    if not ids:
        raise ValueError('No training trace has enough valid temporal context for the wavelet')
    return np.asarray(ids, dtype=np.int64)


@torch.no_grad()
def evaluate(model, dataset, normalization, batch_size, device, kind, weights, log_ratio_weight=None,
             delta_vp_weight=None):
    """Samplewise MAE/RMSE/R2; tracewise signed PCC averaged over nonconstant traces.

    Selection uses scaled L1/L2, optionally plus paired log-Vp ratio error (L8).
    Null metrics explicitly represent missing/constant targets, not zero scores.
    """
    if not len(dataset):
        raise ValueError('Validation/test needs labeled wells')
    model.eval()
    state = model.estimate_wavelet()
    native = normalization.get('contrast_kind') == 'delta_vp'
    qweight = 0. if native else ((weights[7] if len(weights) == 8 else 0.) if log_ratio_weight is None else log_ratio_weight)
    if not np.isfinite(qweight) or qweight < 0:
        raise ValueError('Validation log-ratio weight must be finite and nonnegative')
    totals = [dict(n=0, abs=0., sq=0., y=0., yy=0., corr=0., corr_n=0) for _ in range(4)]
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        batch = move(batch, device)
        out = predict(model, batch, state)
        for channel in range(3 if native else 4):
            if channel < 2:
                p, t = out['vp'][:, channel], batch['vp'][:, channel]
                mask = batch['vp_mask'][:, channel]
            elif channel == 2:
                p = out['vp'][:, 1]-out['vp'][:, 0]
                t = batch['vp'][:, 1]-batch['vp'][:, 0]
                mask = batch['vp_mask'].all(dim=1)
            else:
                mask = batch['vp_mask'].all(dim=1)
                p = out['vp'][:, 1].log()-out['vp'][:, 0].log()
                # Invalid zeros are clamped only as placeholders, never scored.
                labels = batch['vp'].clamp_min(1e-12)
                t = labels[:, 1].log()-labels[:, 0].log()
            acc = totals[channel]
            for a, b, m in zip(p, t, mask):
                a, b = a[m].double(), b[m].double()
                if not len(a):
                    continue
                error = a-b
                acc['n'] += len(a); acc['abs'] += error.abs().sum().item()
                acc['sq'] += error.square().sum().item()
                acc['y'] += b.sum().item(); acc['yy'] += b.square().sum().item()
                ac, bc = a-a.mean(), b-b.mean()
                denom = ac.norm()*bc.norm()
                if denom > 1e-12:
                    acc['corr'] += ((ac*bc).sum()/denom).item(); acc['corr_n'] += 1
    metrics = {}
    losses = []
    names = ('vp_base', 'vp_monitor', 'delta_vp') if native else ('vp_base', 'vp_monitor', 'delta_vp', 'log_vp_ratio')
    for channel, name in enumerate(names):
        a = totals[channel]; n = a['n']
        sst = a['yy']-a['y']**2/n if n else 0
        mae_key, rmse_key = ('mae', 'rmse') if channel == 3 else ('mae_m_s', 'rmse_m_s')
        metrics[name] = {'samples': n, mae_key: a['abs']/n if n else None,
                         rmse_key: (a['sq']/n)**.5 if n else None,
                         'r2_samplewise': 1-a['sq']/sst if sst > 1e-10 else None,
                         'pcc_trace_mean': a['corr']/a['corr_n'] if a['corr_n'] else None}
        if channel < 2 and n:
            scale = normalization['vp_scales'][channel]
            loss = a['abs']/n/scale if kind == 'mae' else a['sq']/n/scale**2
            losses.append((channel, loss))
        if channel == 3 and qweight:
            if not n or not normalization.get('log_vp_ratio_samples', 0):
                raise ValueError('Log-ratio validation requires paired training and validation labels')
            scale = normalization['log_vp_ratio_scale']
            qloss = a['abs']/n/scale if kind == 'mae' else a['sq']/n/scale**2
    if not losses or not any(weights[c] > 0 for c, _ in losses):
        raise ValueError('No validation labels for positive supervised selection weights')
    metrics['selection_loss'] = sum(weights[c]*v for c, v in losses)
    metrics['selection_terms'] = {f'L{c+1}': v for c, v in losses}
    if qweight:
        metrics['selection_loss'] += qweight*qloss
        metrics['selection_terms']['L8'] = qloss
    if native and len(weights) >= 8:
        a = totals[2]
        if not a['n']:
            raise ValueError('Native validation requires paired labels on baseline coordinates')
        scale = normalization['delta_vp_scale']
        dloss = a['abs']/a['n']/scale if kind == 'mae' else a['sq']/a['n']/scale**2
        dweight = weights[7] if delta_vp_weight is None else float(delta_vp_weight)
        if not np.isfinite(dweight) or dweight < 0:
            raise ValueError('Invalid validation_delta_vp_weight')
        metrics['selection_terms']['L8'] = dloss
        metrics['selection_loss'] += dweight*dloss
    return metrics


def train(config, output, device_name='auto', tracker=None):
    from .tracking import Tracker
    if tracker is not None:
        return _train_impl(config, output, device_name, tracker)
    with Tracker(config) as tracker:
        return _train_impl(config, output, device_name, tracker)


def _train_impl(config, output, device_name, tracker):
    if Path(output).exists():
        raise FileExistsError(f'Experiment directory already exists: {output}')
    tcfg = config['training']
    kind = tcfg.get('criterion', 'mae').lower()
    if kind not in ('mae', 'mse'):
        raise ValueError('criterion must be mae or mse')
    weights = list(tcfg['weights'])
    native = config['data'].get('event_registration') == 'learned'
    if not native and config['model'].get('parameterization') == 'base_delta':
        raise ValueError('base_delta requires data.event_registration: learned')
    registration_options = dict(config.get('registration', {})) if native else None
    if native and (len(weights) != 9 or config['model'].get('parameterization') != 'base_delta'):
        raise ValueError('Learned registration requires nine loss weights and model.parameterization: base_delta')
    if native and registration_options.get('auxiliary_source') == 'off' and weights[8] != 0:
        raise ValueError('Set L9 weight to zero when auxiliary_source is off')
    if len(weights) not in (6, 7, 8, 9) or not np.isfinite(weights).all() or min(weights) < 0 or sum(weights[:2]) <= 0:
        raise ValueError('Need six, seven or eight finite nonnegative weights and supervised validation weight')
    if tcfg.get('cosine_weight', .01) < 0 or tcfg.get('epochs', 0) < 1 or tcfg.get('max_minutes', 60) <= 0:
        raise ValueError('Invalid training budget or cosine weight')
    qselection = tcfg.get('validation_log_ratio_weight')
    if qselection is not None and (not np.isfinite(qselection) or qselection < 0):
        raise ValueError('Validation log-ratio weight must be finite and nonnegative')
    shift_description = shift_metadata(float(config.get('inference', {}).get('time_shift_datum_ms', 0.)), native)
    seed = int(tcfg.get('seed', 31))
    balancer = LossBalancer(weights, tcfg.get('loss_balancing'), seed=seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(tcfg.get('cpu_threads', 1))
    device = device_for(device_name)
    data = PairedData(config)
    if len(weights) >= 8 and not data.normalization['delta_vp_samples' if native else 'log_vp_ratio_samples']:
        raise ValueError('L8 requires at least one paired valid training Vp sample')
    for split in ('train', 'val', 'test'):
        if not len(data.splits[split]):
            raise ValueError(f'Empty {split} wells: supply explicit whole-well splits')
    model_config = dict(samples=data.samples, dt_ms=config['sampling']['dt_ms'],
                        duration_s=config['wavelet']['duration_s'],
                        width=config['model'].get('width', 8),
                        shift_log_limit=config['model'].get('shift_log_limit', .5),
                        vp_centers=data.normalization['vp_centers'])
    if native:
        model_config.update(parameterization='base_delta', max_shift_ms=registration_options.get('max_shift_ms', 12.),
            interval_fraction_limit=config['model'].get('interval_fraction_limit', .25),
            delta_vp_fraction_limit=config['model'].get('delta_vp_fraction_limit', .5),
            boundary_mode=registration_options.get('boundary_mode', 'valid'),
            seismic_zero_value=-data.normalization['seismic_mean']/data.normalization['seismic_std'])
    model = Inverse4D(**model_config).to(device)
    ids = eligible_indices(data, model.kernel_size, registration_options)
    eligible_count = len(ids)
    trace_limit = tcfg.get('seismic_trace_limit')
    if trace_limit is not None:
        if not isinstance(trace_limit, int) or trace_limit < 1:
            raise ValueError('seismic_trace_limit must be a positive integer')
        ids = np.sort(np.random.default_rng(seed).choice(ids, min(trace_limit, len(ids)), replace=False))
    reference_count = min(int(config['wavelet'].get('reference_count', 8)), len(ids))
    if reference_count < 1:
        raise ValueError('reference_count must be positive')
    reference_ids = ids[np.linspace(0, len(ids)-1, reference_count, dtype=int)]
    model.set_reference(torch.stack([data.item(i)['input'] for i in reference_ids]))
    labeled = DataLoader(data.dataset('train'), batch_size=tcfg.get('labeled_batch', 4), shuffle=True)
    seismic_loader = DataLoader(PairDataset(data, ids, False),
                               batch_size=tcfg.get('seismic_batch', 32), shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg.get('lr', 3e-4),
                                 weight_decay=tcfg.get('weight_decay', 1e-4))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)  # never erase experiments
    (output/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    manifest = {'seed': seed, 'device': str(device), 'torch': torch.__version__,
                'numpy': np.__version__, 'python': platform.python_version(),
                'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                'determinism': 'seeded; deterministic cuDNN; all backend operations not guaranteed',
                'train_indices': ids.tolist(), 'reference_indices': reference_ids.tolist(),
                'excluded_insufficient_context': len(data.train_indices)-eligible_count,
                'eligible_training_traces': eligible_count,
                'splits': {k: v.tolist() for k, v in data.splits.items()},
                'normalization': data.normalization,
                'metadata': [s.metadata for s in data.surveys],
                'physics': 'Gardner 5/8 forward difference / upper Vp; upper-sample interfaces; true convolution',
                'wavelet': 'fixed training references; zero DC; unknown learned constant phase; no dropout',
                'shift': 'interval milliseconds; dt*expm1(limit*tanh(head)); not cumulative event shift'}
    manifest['derived_time_shift'] = shift_description
    manifest['loss_balancing'] = dict(options=balancer.options, base_weights=weights,
        coefficient_budget=float(sum(weights)), validation='fixed base weights; never adaptive',
        observations='training loss values only; window-delayed controller; no extra backward passes')
    manifest['objective'] = {6: 'legacy L1-L6', 7: 'L1-L7 with scaled seismic difference',
                             8: 'L1-L8 with paired supervised log-Vp contrast',
                             9: 'native-monitor L1-L9; direct delta Vp; product residual; local NCC'}[len(weights)]
    if native:
        from .registration import boundary_metadata
        manifest.update(input_channels=['baseline', 'native_monitor'], label_time_coordinate='baseline',
            shift='effective interval ms from differences of bounded continuous S; raw increments dt*fraction*tanh(head); S[0]=0',
            physical_residual='(Vp_monitor/Vp_base)*(1+interval_shift/dt)-1',
            registration=dict(**registration_options, anchor='S[0]=0; zero changes above first ROI sample',
                deposition='linear interface-amplitude splat before shared-wavelet convolution',
                determinism='CUDA scatter_add may be nondeterministic',
                masks='ROI without edge erosion under zero external context' if model.padding_samples else 'fixed maximum-shift support independent of predictions'),
            boundary=boundary_metadata(model))
    dump_json(manifest, output/'manifest.json')
    tracker.start(output)
    tracker.summary({'dataset/traces': data.n, 'dataset/training_traces': len(ids),
                     'dataset/train_wells': len(data.splits['train']),
                     'dataset/validation_wells': len(data.splits['val']),
                     'dataset/test_wells': len(data.splits['test'])})
    tracker.summary({'normalization/seismic_std': data.normalization['seismic_std'],
                     'normalization/seismic_difference_std': data.normalization['seismic_difference_std'],
                     'normalization/seismic_difference_scale': data.normalization['seismic_difference_scale'],
                     'objective/lambda7': weights[6] if len(weights) >= 7 else 0,
                     'objective/lambda8': weights[7] if len(weights) >= 8 else 0,
                     **({'objective/lambda9': weights[8], 'normalization/delta_vp_scale_m_s': data.normalization['delta_vp_scale']}
                        if native else {'normalization/log_vp_ratio_scale': data.normalization['log_vp_ratio_scale']})})
    tracker.summary({'balancing/method': balancer.method})
    start, best, step = time.monotonic(), float('inf'), 0
    budget_s = 60*tcfg.get('max_minutes', 60)
    history = []
    for epoch in range(tcfg['epochs']):
        model.train()
        label_iter = iter(labeled)
        accum, batches = {}, 0
        for seismic_batch in seismic_loader:
            try:
                label_batch = next(label_iter)
            except StopIteration:
                label_iter = iter(labeled); label_batch = next(label_iter)
            seismic_batch, label_batch = move(seismic_batch, device), move(label_batch, device)
            optimizer.zero_grad(set_to_none=True)
            # One reference forward per update, shared by both routes.
            wavelet = model.estimate_wavelet()
            labeled_output = predict(model, label_batch, wavelet)
            output_seismic = predict(model, seismic_batch, wavelet)
            terms = supervised_terms(labeled_output, label_batch, data.normalization['vp_scales'], kind,
                log_ratio_scale=data.normalization['log_vp_ratio_scale'] if len(weights) == 8 else None,
                delta_vp_scale=data.normalization['delta_vp_scale'] if native else None)
            physical, diagnostics, _ = physics_terms(output_seismic, seismic_batch, model.dt_ms,
                data.normalization['seismic_std'], kind, tcfg.get('cosine_weight', .01),
                difference_scale=data.normalization['seismic_difference_scale'] if len(weights) >= 7 else None,
                registration_options=registration_options)
            terms.update(physical)
            for c in range(2):
                diagnostics[f'vp_mae_{c+1}_m_s'] = masked_error(labeled_output['vp'][:, c:c+1],
                    label_batch['vp'][:, c:c+1], label_batch['vp_mask'][:, c:c+1])
            effective_weights = balancer.weights.tolist()
            loss = total_loss(terms, effective_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get('gradient_clip', 10.), error_if_nonfinite=True)
            optimizer.step()
            observed = {k: v.detach().item() for k, v in {**terms, **diagnostics, 'loss': loss}.items()}
            observed['loss_fixed'] = sum(weights[i]*observed[f'L{i+1}'] for i in range(len(weights)))
            for i, coefficient in enumerate(effective_weights):
                observed[f'lambda_L{i+1}'] = coefficient
                observed[f'weighted_L{i+1}'] = coefficient*observed[f'L{i+1}']
            for k, v in observed.items():
                accum[k] = accum.get(k, 0.) + v
            # Update only after using this batch, from detached values already logged.
            # Validation always uses the original fixed weights above.
            available = None
            if balancer.adaptive:
                masks = label_batch['vp_mask']
                available = [bool(masks[:, c].any().item()) for c in range(2)]+[True]*(len(weights)-2)
                if len(weights) >= 8:
                    available[7] = bool(masks.all(dim=1).any().item())
            balancer.observe([observed[f'L{i+1}'] for i in range(len(weights))], available)
            batches += 1; step += 1
            log_interval = int(tcfg.get('log_every_steps', 100))
            if log_interval > 0 and step % log_interval == 0:
                print(f'progress epoch={epoch+1} batch={batches}/{len(seismic_loader)} '
                      f'step={step} loss={loss.detach().item():.6g} '
                      f'elapsed_s={time.monotonic()-start:.1f}', flush=True)
            if time.monotonic()-start >= budget_s:
                break
        # Always validate/checkpoint a partial epoch when the time budget expires.
        val = evaluate(model, data.dataset('val'), data.normalization,
                       tcfg.get('labeled_batch', 4), device, kind, weights,
                       tcfg.get('validation_log_ratio_weight'), tcfg.get('validation_delta_vp_weight'))
        row = {'epoch': epoch+1, 'steps': step, 'elapsed_s': time.monotonic()-start,
               **{k: v/batches for k, v in accum.items()}, 'validation_loss': val['selection_loss']}
        row.update(balance_updates=balancer.updates, balance_observed_batches=balancer.observations,
                   balance_skipped_batches=balancer.skipped)
        history.append(row)
        with (output/'metrics.csv').open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(row)); writer.writeheader(); writer.writerows(history)
        improved = val['selection_loss'] < best
        best = min(best, val['selection_loss'])
        checkpoint = {'config': config, 'model_config': model_config, 'model_state': model.state_dict(),
                      'normalization': data.normalization, 'optimizer_state': optimizer.state_dict(),
                      'epoch': epoch+1, 'step': step, 'best_validation_loss': best, 'validation': val,
                      'loss_balancing_state': balancer.state_dict(), 'effective_weights': effective_weights,
                      'epoch_mean_weights': [row[f'lambda_L{i+1}'] for i in range(len(weights))],
                      'reference_indices': reference_ids.tolist(), 'train_indices': ids.tolist(),
                      'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(),
                      'python_rng': random.getstate(),
                      'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        atomic_save(checkpoint, output/'last.ckpt')
        if improved:
            atomic_save(checkpoint, output/'best.ckpt')
        dump_json(balancer.state_dict(), output/'loss_balancing.json')
        tracker.log_epoch(row, val)
        tracker.images(model, data, epoch+1)
        tracker.best_images(model, data, epoch+1, improved, best)
        print(f'epoch={epoch+1} steps={step} loss={row["loss"]:.6g} val={val["selection_loss"]:.6g}', flush=True)
        if time.monotonic()-start >= budget_s:
            break
    best_model, saved = load_model(output/'best.ckpt', device)
    tracker.summary({f'selected_weights/L{i+1}': value for i, value in enumerate(saved['effective_weights'])})
    dump_json(dict(selected_epoch=saved['epoch'], base_weights=weights,
        last_used_weights=saved['effective_weights'], epoch_mean_weights=saved['epoch_mean_weights'],
        controller=saved['loss_balancing_state'], validation_uses_adaptive_weights=False), output/'selected_weights.json')
    if not tcfg.get('evaluate_test_after_training', True):
        dump_json({'executed': False, 'reason': 'pilot: test labels reserved for final evaluation',
                   'best_epoch': saved['epoch']}, output/'test_evaluation.json')
        tracker.summary({'best_epoch': saved['epoch'], 'test_evaluation_executed': False})
        tracker.images(best_model, data, saved['epoch'], label=f'best_epoch_{saved["epoch"]:04d}', force=True)
        return output/'best.ckpt'
    final = evaluate(best_model, data.dataset('test'), data.normalization,
                     tcfg.get('labeled_batch', 4), device, kind, weights,
                     tcfg.get('validation_log_ratio_weight'), tcfg.get('validation_delta_vp_weight'))
    dump_json({'best_epoch': saved['epoch'], 'test': final,
               'budget_note': 'training loop budget; setup, validation and IO add overhead'}, output/'test_metrics.json')
    tracker.final(best_model, data, saved['epoch'], final)
    return output/'best.ckpt'


def load_model(checkpoint, device='cpu'):
    device = torch.device(device)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model = Inverse4D(**saved['model_config']).to(device)
    model.set_reference(saved['model_state']['reference'])
    model.load_state_dict(saved['model_state'])
    model.eval()
    return model, saved


@torch.no_grad()
def infer(checkpoint, output, device_name='auto', batch_size=32, plots=True):
    device = device_for(device_name)
    model, saved = load_model(checkpoint, device)
    torch.set_num_threads(saved['config']['training'].get('cpu_threads', 1))
    data = PairedData(saved['config'], normalization=saved['normalization'])
    if data.samples != model.samples:
        raise ValueError('Export length differs from checkpoint')
    if model.parameterization == 'base_delta':
        from .native_inference import infer_native
        return infer_native(checkpoint, output, model, saved, data, device, batch_size, plots)
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    wavelet = model.estimate_wavelet()
    shapes = {k: (data.n, c, data.samples) for k, c in {
        'vp_base': 1, 'vp_monitor': 1, 'delta_vp': 1, 'time_shift_interval_ms': 1, 'time_shift_ms': 1,
        'tau_vp': 1, 'tau_shift': 1, 'seismic_base_estimated': 1, 'seismic_monitor_estimated': 1}.items()}
    arrays = {k: np.lib.format.open_memmap(output/f'{k}.npy', mode='w+', dtype='float32', shape=s)
              for k, s in shapes.items()}
    valid_map = np.lib.format.open_memmap(output/'seismic_valid_mask.npy', mode='w+', dtype='bool',
                                         shape=(data.n, 2, data.samples))
    shift_mask = np.lib.format.open_memmap(output/'time_shift_valid_mask.npy', mode='w+', dtype='bool',
                                         shape=(data.n, 1, data.samples))
    shift_datum = float(saved['config'].get('inference', {}).get('time_shift_datum_ms', 0.))
    shift_info = shift_metadata(shift_datum)
    reconstruction = {name: dict(n=0, absolute=0., squared=0., cosine=0., traces=0)
                      for name in ('baseline', 'monitor', 'difference')}
    tau_sum, tau_count = 0., 0
    shift_totals = {key: dict(n=0, minimum=float('inf'), maximum=-float('inf'), total=0., squares=0.)
                    for key in ('interval', 'cumulative')}
    for batch in DataLoader(data.dataset('all'), batch_size=batch_size, shuffle=False):
        ids = batch['index'].numpy()
        batch = move(batch, device)
        out = model(batch['input'], wavelet)
        _, seismic = vp_seismic(out['vp'], out['wavelet'])
        tau_vp, tau_shift, _ = tau_residual(out['vp'], out['time_shift_interval_ms'], model.dt_ms)
        valid = seismic_valid_mask(batch['seismic_context_mask'], model.kernel_size) & batch['seismic_mask']
        valid_map[ids] = valid.cpu().numpy()
        for c, name in enumerate(reconstruction):
            if c < 2:
                p, t, m = seismic[:, c], batch['seismic'][:, c], valid[:, c]
            else:
                p, t = seismic[:, 1]-seismic[:, 0], batch['seismic'][:, 1]-batch['seismic'][:, 0]
                m = valid.all(dim=1)
            acc = reconstruction[name]
            error = (p[m]-t[m]).double()
            acc['n'] += error.numel(); acc['absolute'] += error.abs().sum().item()
            acc['squared'] += error.square().sum().item()
            for pi, ti, mi in zip(p, t, m):
                pv, tv = pi[mi].double(), ti[mi].double()
                if tv.norm() > 1e-8:
                    acc['cosine'] += 1-((pv*tv).sum()/(pv.norm().clamp_min(1e-8)*tv.norm())).clamp(-1, 1).item()
                    acc['traces'] += 1
        tau_mask = batch['seismic_mask'].all(dim=1, keepdim=True)
        tau_sum += (tau_vp-tau_shift)[tau_mask].abs().double().sum().item()
        tau_count += int(tau_mask.sum())
        values = {**out, 'delta_vp': out['vp_monitor']-out['vp_base'], 'tau_vp': tau_vp, 'tau_shift': tau_shift,
                  'seismic_base_estimated': seismic[:, :1], 'seismic_monitor_estimated': seismic[:, 1:]}
        common = batch['seismic_mask'].all(dim=1, keepdim=True).cpu().numpy()
        shift_mask[ids] = common
        interval = out['time_shift_interval_ms'].cpu().numpy()
        accumulated = cumulative_time_shift(interval, common, shift_datum)
        arrays['time_shift_ms'][ids] = accumulated
        for name, field in (('interval', interval), ('cumulative', accumulated)):
            v = field[common].astype(np.float64)
            if len(v):
                acc = shift_totals[name]
                acc['n'] += len(v); acc['total'] += v.sum(); acc['squares'] += (v*v).sum()
                acc['minimum'] = min(acc['minimum'], float(v.min()))
                acc['maximum'] = max(acc['maximum'], float(v.max()))
        for k, array in arrays.items():
            if k != 'time_shift_ms':
                array[ids] = values[k].cpu().numpy()
    for array in arrays.values():
        array.flush()
    valid_map.flush()
    shift_mask.flush()
    dump_json({'population': 'all paired regional traces, including held-out wells, inference only',
               'amplitude_unit': 'export seismic amplitude',
               'reconstruction': {k: {'samples': v['n'],
                   'mae': v['absolute']/v['n'] if v['n'] else None,
                   'rmse': (v['squared']/v['n'])**.5 if v['n'] else None,
                   'cosine_distance_trace_mean': v['cosine']/v['traces'] if v['traces'] else None}
                   for k, v in reconstruction.items()},
               'tau_residual_mae': tau_sum/tau_count if tau_count else None,
               'shift': {'datum_ms': shift_datum, **{name: {
                   'samples': s['n'], 'min_ms': s['minimum'] if s['n'] else None,
                   'max_ms': s['maximum'] if s['n'] else None,
                   'mean_ms': float(s['total']/s['n']) if s['n'] else None,
                   'rms_ms': float((s['squares']/s['n'])**.5) if s['n'] else None}
                   for name, s in shift_totals.items()}}}, output/'metrics.json')
    np.save(output/'wavelet.npy', wavelet['wavelet'].cpu().numpy())
    np.save(output/'amplitude_spectrum.npy', wavelet['amplitude'].cpu().numpy())
    np.save(output/'wavelet_time_ms.npy', (np.arange(model.kernel_size)-model.kernel_size//2)*model.dt_ms)
    np.save(output/'frequency_hz.npy', np.fft.rfftfreq(model.kernel_size, model.dt_ms/1000))
    np.save(output/'time_ms.npy', data.surveys[0].time)
    np.save(output/'xy.npy', data.surveys[0].xy)
    np.save(output/'source_trace_indices.npy', data.surveys[0].source)
    dump_json({'complete': True, 'axes': ['trace', 'channel', 'time'], 'time_unit': 'ms',
               'time_convention': 'TWT', 'vp_unit': 'm/s', 'all_traces_included': True,
               'phase_rad': wavelet['phase_rad'].item(), 'checkpoint': str(Path(checkpoint).resolve()),
               'checkpoint_epoch': saved['epoch'],
               'shift': 'interval head retained; cumulative event shift derived on common ROI',
               'time_shift': shift_info,
               'boundary': 'upper-sample interfaces; score only seismic_valid_mask',
               'monitor_permutation': data.monitor_order.tolist()}, output/'metadata.json')
    if plots:
        plot_sections(data, arrays, wavelet, model, output, saved['config'].get('wandb', {}), shift_info)
    if saved['config'].get('export', {}).get('segy', False):
        from .segy_export import export_prediction_segy
        export_prediction_segy(output)
    return output


def plot_sections(data, arrays, wavelet, model, output, section_options=None, shift_info=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .tracking import section_indices
    section_options = section_options or {}
    ids, y = section_indices(data.surveys[0].xy, section_options.get('section_max_traces', 256),
                             section_options.get('section_y'))
    roi = np.stack([data.raw(int(i))[1] for i in ids])
    common = roi.all(axis=1)
    x, time = data.surveys[0].xy[ids, 0], data.surveys[0].time
    xunit = 'm' if data.surveys[0].metadata.get('coordinate_unit_codes') == [1] else 'unidade de origem'
    datum = (shift_info or {}).get('datum_ms', 0.)
    dump_json(dict(trace_indices=ids.tolist(), y=y, plane='X-TWT, constant Y', time_shift=shift_info), output/'section.json')
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, constrained_layout=True)
    axes = axes.ravel()
    vp_min = min(float(arrays[k][ids, 0][common].min()) for k in ('vp_base', 'vp_monitor'))
    vp_max = max(float(arrays[k][ids, 0][common].max()) for k in ('vp_base', 'vp_monitor'))
    for ax, key, title in zip(axes, ('vp_base', 'vp_monitor', 'delta_vp', 'time_shift_ms'),
                              ('Vp base (m/s)', 'Vp monitor (m/s)', 'Delta Vp (m/s)', 'Time shift S (ms; datum no topo da ROI)')):
        values = np.where(common, arrays[key][ids, 0], np.nan)
        limit = max(float(np.nanmax(np.abs(values))), 1e-8)
        kwargs = dict(vmin=vp_min, vmax=vp_max, cmap='viridis') if key.startswith('vp_') else dict(
            vmin=-limit, vmax=limit, cmap='RdBu_r')
        im = ax.pcolormesh(x, time, values.T, shading='nearest', rasterized=True, **kwargs)
        ax.set(title=title, xlabel=f'X ({xunit})', ylabel='TWT (ms)', ylim=(time[-1], time[0]))
        fig.colorbar(im, ax=ax)
    for ax in axes[:2]:
        ax.set_xlabel('')
    fig.suptitle(f'Seção X–TWT, Y={y:g}; S inicial={datum:g} ms por segmento da ROI')
    fig.savefig(output/'sections.png', dpi=140); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True, constrained_layout=True)
    for ax, key, title in zip(axes, ('time_shift_interval_ms', 'time_shift_ms'),
                              ('Delta do time shift δt (ms)', 'Time shift S (ms; datum no topo da ROI)')):
        values = np.where(common, arrays[key][ids, 0], np.nan)
        limit = max(float(np.nanmax(abs(values))), 1e-8)
        im = ax.pcolormesh(x, time, values.T, shading='nearest', rasterized=True, cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.set(title=title, xlabel=f'X ({xunit})', ylabel='TWT (ms)', ylim=(time[-1], time[0]))
        fig.colorbar(im, ax=ax, label='ms')
    fig.suptitle(f'Y={y:g}; escalas próprias para δt e S; S inicial={datum:g} ms por segmento')
    fig.savefig(output/'time_shifts.png', dpi=140); plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot((np.arange(model.kernel_size)-model.kernel_size//2)*model.dt_ms,
            wavelet['wavelet'].detach().cpu().numpy().ravel())
    ax.set(xlabel='Lag (ms)', ylabel='Amplitude', title='Wavelet compartilhada estimada')
    fig.savefig(output/'wavelet.png', dpi=140); plt.close(fig)
    # A held-out well remains in regional inference and in this diagnostic.
    index = int(data.splits['test'][0])
    sample = data.item(index, labels=True)
    observed = sample['seismic'].numpy()
    predicted = np.concatenate([arrays[k][index] for k in ('seismic_base_estimated', 'seismic_monitor_estimated')])
    valid = seismic_valid_mask(sample['seismic_context_mask'][None], model.kernel_size)[0].numpy() & sample['seismic_mask'].numpy()
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for c, title in enumerate(('Base', 'Monitor', 'Monitor - base')):
        p = predicted[c] if c < 2 else predicted[1]-predicted[0]
        t = observed[c] if c < 2 else observed[1]-observed[0]
        m = valid[c] if c < 2 else valid.all(axis=0)
        axes[0, c].plot(data.surveys[0].time, np.where(m, t, np.nan), label='Observada')
        axes[0, c].plot(data.surveys[0].time, np.where(m, p, np.nan), label='Reconstruída')
        axes[0, c].set(title=title, xlabel='TWT (ms)', ylabel='Amplitude'); axes[0, c].legend()
        vp = arrays['vp_base'][index, 0] if c == 0 else arrays['vp_monitor'][index, 0]
        if c == 2:
            vp = arrays['delta_vp'][index, 0]
            target = sample['vp'][1].numpy()-sample['vp'][0].numpy()
            vm = sample['vp_mask'].all(dim=0).numpy()
        else:
            target, vm = sample['vp'][c].numpy(), sample['vp_mask'][c].numpy()
        axes[1, c].plot(data.surveys[0].time, vp, label='Estimado')
        axes[1, c].plot(data.surveys[0].time, np.where(vm, target, np.nan), label='Label reservado')
        axes[1, c].set(xlabel='TWT (ms)', ylabel='Vp / Delta Vp (m/s)'); axes[1, c].legend()
    fig.suptitle(f'Traço de teste {index}; não usado no treino')
    fig.savefig(output/'heldout_trace.png', dpi=140); plt.close(fig)
