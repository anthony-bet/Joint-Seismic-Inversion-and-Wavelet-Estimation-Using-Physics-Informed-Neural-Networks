"""Wait for the current experiment, activate tested changes, compare and retrain.

No reference shifts are read. Test labels are reserved for the final full run.
Production files are guarded by hashes so delayed activation cannot overwrite
intervening researcher edits. The current experiment is never interrupted.
"""
import argparse
import copy
import ctypes
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import yaml


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def pid_alive(pid):
    if os.name == 'nt':
        # os.kill(pid, 0) is unsafe on Windows: use read-only process queries.
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return None if ctypes.get_last_error() == 5 else False
        code = ctypes.c_uint32()
        try:
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return None


def previous_complete(previous):
    path = Path(previous)/'status.json'
    if not path.exists():
        return False
    status = json.loads(path.read_text(encoding='utf-8'))
    stage = status.get('stage')
    if stage in ('failed', 'stopped', 'cancelled'):
        raise RuntimeError(f'Previous experiment ended with stage={stage}; no new training started')
    if stage != 'complete':
        if status.get('pid') and pid_alive(status['pid']) is False:
            raise RuntimeError('Previous process exited without completion; no new training started')
        return False
    meta = json.loads((Path(previous)/'prediction/metadata.json').read_text(encoding='utf-8'))
    export = json.loads((Path(previous)/'prediction/segy/manifest.json').read_text(encoding='utf-8'))
    if not meta.get('complete') or not export.get('complete') or not export['products'].get('time_shift_ms', {}).get('verified'):
        raise RuntimeError('Previous inference/cumulative SEG-Y export is not verified complete')
    return True


def activate(workspace, preparation, output):
    manifest = json.loads((preparation/'activation_manifest.json').read_text(encoding='utf-8'))
    for relative, expected in manifest['original_hashes'].items():
        target = (workspace/relative).resolve()
        if not target.is_relative_to(workspace) or digest(target) != expected:
            raise RuntimeError(f'Workspace changed since preparation: {relative}; refusing to overwrite')
    for relative, expected in manifest['prepared_hashes'].items():
        source = (preparation/relative).resolve()
        target = (workspace/relative).resolve()
        if relative not in manifest['original_hashes'] or not target.is_relative_to(workspace):
            raise RuntimeError(f'Prepared target is not guarded inside the workspace: {relative}')
        if not source.is_relative_to(preparation) or digest(source) != expected:
            raise RuntimeError(f'Prepared file changed after testing: {relative}')
    applied = []
    try:
        for relative in manifest['prepared_hashes']:
            target = workspace/relative
            if target.exists():
                backup = output/'activation_backup'/relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, backup)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix+'.auto_weights.tmp')
            shutil.copy2(preparation/relative, temporary)
            os.replace(temporary, target)
            applied.append(relative)
    except Exception:
        for relative in reversed(applied):
            backup = output/'activation_backup'/relative
            if backup.exists():
                shutil.copy2(backup, workspace/relative)
            else:
                (workspace/relative).unlink()
        raise
    save_json(output/'activation.json', dict(activated_at=datetime.now().astimezone().isoformat(),
        previous_hashes=manifest['original_hashes'], activated_hashes=manifest['prepared_hashes']))


def choose_method(records):
    import numpy as np
    methods = ('fixed', 'dwa', 'relobralo')
    summary = {}
    for method in methods:
        subset = [r for r in records if r['method'] == method]
        scores = np.array([r['validation']['selection_loss'] for r in subset])
        if len(scores) != 2 or len({r['seed'] for r in subset}) != 2 or not np.isfinite(scores).all() or (scores < 0).any():
            raise ValueError('Need two finite-seed validation results per method')
        summary[method] = dict(mean_validation=float(scores.mean()), std_validation=float(scores.std(ddof=1)),
                               seeds=[r['seed'] for r in subset], scores=scores.tolist())
    # The user requested an automatic strategy. Fixed is an honest control;
    # the chosen automatic method is experimental if that control is better.
    selected = min(('dwa', 'relobralo'), key=lambda name: summary[name]['mean_validation'])
    return dict(selected=selected, methods=summary,
        adaptive_beats_fixed=summary[selected]['mean_validation'] < summary['fixed']['mean_validation'],
        scope='best of two tested adaptive methods in short development pilots; not a global optimum',
        reference_shift_used=False, test_labels_used_for_selection=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after', required=True)
    parser.add_argument('--preparation', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    workspace = Path(__file__).resolve().parents[1]
    previous, preparation, root = (Path(x).resolve() for x in (args.after, args.preparation, args.output))
    if not all(p.is_relative_to(workspace) for p in (previous, preparation, root)):
        raise ValueError('Workflow paths must stay inside this workspace')
    root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, root/Path(__file__).name)
    started = time.monotonic()

    def status(stage, **fields):
        save_json(root/'status.json', dict(stage=stage, pid=os.getpid(),
            previous=str(previous), elapsed_s=time.monotonic()-started,
            updated_at=datetime.now().astimezone().isoformat(), **fields))
        print(stage, fields, flush=True)

    def check_cancel():
        if (root/'CANCEL').exists():
            raise RuntimeError('Workflow cancelled before the next stage')

    try:
        status('waiting_previous', explanation='Waiting for training, inference and cumulative SEG-Y export')
        while not previous_complete(previous):
            check_cancel()
            if time.monotonic()-started > 10800:
                raise TimeoutError('Previous experiment did not finish within three hours')
            time.sleep(15)
        check_cancel()
        status('activating')
        activate(workspace, preparation, root)
        environment = os.environ.copy()
        environment['PYTHONPATH'] = str(workspace/'src')
        status('tests')
        with (root/'tests.log').open('w', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_fourd*.py', '-v'],
                cwd=workspace, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        # Delay all seismic-inversion imports until after guarded activation.
        import torch
        from seismic_inversion.fourd.synthetic import make_example
        from seismic_inversion.fourd.engine import train, infer, load_model
        status('smoke_cuda')
        smoke = root/'smoke'; smoke.mkdir()
        config = make_example(smoke/'fixture')
        config['training']['weights'].append(1.)
        config['training'].update(criterion='mse', loss_balancing=dict(method='relobralo', warmup_steps=0, update_every=1))
        checkpoint = train(config, smoke/'training', 'cuda')
        infer(checkpoint, smoke/'prediction', 'cuda', batch_size=3)
        base = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
        base['data']['pair'] = str(Path(base['data']['pair']).resolve())
        candidates = []
        for seed in (31, 73):
            for method in ('fixed', 'dwa', 'relobralo'):
                check_cancel()
                name = f'{method}_seed{seed}'
                config = copy.deepcopy(base)
                config['training'].update(seed=seed, epochs=24, max_minutes=1.5, seismic_trace_limit=1024,
                    evaluate_test_after_training=False, validation_log_ratio_weight=1., log_every_steps=0,
                    loss_balancing=dict(method=method, warmup_steps=64, update_every=16,
                        temperature=2. if method == 'dwa' else .5, alpha=.9,
                        lookback_probability=.99, min_factor=.25, max_factor=4.))
                config['export'] = {'segy': False}
                config['wandb'].update(enabled=True, mode='online', name=root.name+'_'+name,
                                       group=root.name, image_every_epochs=0)
                status('pilots', current=name, completed=len(candidates), total=6)
                checkpoint = train(config, root/'pilots'/name, 'cuda')
                model, saved = load_model(checkpoint, 'cpu')
                last = torch.load(checkpoint.parent/'last.ckpt', map_location='cpu', weights_only=False)
                if last['step'] != 768:
                    raise RuntimeError(f'{name} did not complete the predefined 768 updates; no unequal comparison')
                candidates.append(dict(method=method, seed=seed, checkpoint=str(checkpoint), epoch=saved['epoch'],
                    validation=saved['validation'], steps=last['step'], weights=saved['effective_weights']))
                del model, saved, last
                import wandb
                wandb.teardown()
                save_json(root/'pilot_results.json', candidates)
        selection = choose_method(candidates)
        selection['frozen_at'] = datetime.now().astimezone().isoformat()
        save_json(root/'selection.json', selection)
        selected = selection['selected']
        config = copy.deepcopy(base)
        config['training']['loss_balancing'] = copy.deepcopy(
            next(yaml.safe_load(Path(r['checkpoint']).parent.joinpath('config.yaml').read_text(encoding='utf-8'))
                 for r in candidates if r['method'] == selected)['training']['loss_balancing'])
        # Full protocol, not the pilot's trace limit/epoch budget/test suppression.
        config['training'].update(seed=31, max_minutes=60, epochs=10000, evaluate_test_after_training=True)
        config['training'].pop('seismic_trace_limit', None)
        config['export'] = {'segy': True}
        config['wandb'].update(enabled=True, mode='online', name=root.name+'_'+selected+'_full', group=root.name)
        selected_config = root/'selected_config.yaml'
        selected_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        check_cancel()
        status('full_training', method=selected, adaptive_beats_fixed=selection['adaptive_beats_fixed'],
               output=str(root/'full_run'))
        with (root/'full_launcher.log').open('w', encoding='utf-8', buffering=1) as log:
            subprocess.run([sys.executable, '-u', 'scripts/train-and-infer-4d.py', '--config', str(selected_config),
                '--output', str(root/'full_run'), '--device', 'cuda'], cwd=workspace,
                env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not previous_complete(root/'full_run'):
            raise RuntimeError('Full experiment did not finish its inference/SEG-Y pipeline')
        status('complete', method=selected, output=str(root/'full_run'))
        return 0
    except Exception as exc:
        status('failed', error=f'{type(exc).__name__}: {exc}')
        with (root/'failure.txt').open('w', encoding='utf-8') as log:
            traceback.print_exc(file=log)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
