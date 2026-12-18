"""Capture exact best-so-far models; append W&B media only after training closes.

The active trainer is never restarted or modified in memory. Historical epochs
whose selected checkpoint/images were not retained are recorded as unavailable.
No backward global steps, training metric rewrites, or test-label figures.
"""
import argparse
import csv
import ctypes
from datetime import datetime
import io
import json
import os
from pathlib import Path
import shutil
import time
import traceback
import torch
from seismic_inversion.fourd.best_tracking import best_history, best_media, define_best_metrics, log_best_media


def save(path,value):
    path=Path(path); temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
    os.replace(temporary,path)


def read_shared_checkpoint(path):
    """Allow the Windows trainer's atomic rename even during this read."""
    if os.name != 'nt':
        content=Path(path).read_bytes()
    else:
        import msvcrt
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.CreateFileW.argtypes=[ctypes.c_wchar_p,ctypes.c_uint32,ctypes.c_uint32,
                                    ctypes.c_void_p,ctypes.c_uint32,ctypes.c_uint32,ctypes.c_void_p]
        kernel.CreateFileW.restype=ctypes.c_void_p
        kernel.CloseHandle.argtypes=[ctypes.c_void_p]
        handle=kernel.CreateFileW(str(Path(path).resolve()),0x80000000,7,None,3,128,None)
        if handle==ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_last_error(),'Cannot read shared checkpoint')
        try:
            descriptor=msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY)
        except Exception:
            kernel.CloseHandle(handle)
            raise
        with os.fdopen(descriptor,'rb') as stream:
            content=stream.read()
    return content,torch.load(io.BytesIO(content),map_location='cpu',weights_only=False)


def paths_at(directory):
    names=('inversion_x_twt','time_shifts_x_twt','seismic_x_twt','wavelet','training_trace','registration_x_twt')
    paths={name:Path(directory)/f'{name}.png' for name in names}
    if all(path.is_file() and path.stat().st_size>0 for path in paths.values()):
        return paths
    return None


def completed(run_root):
    status=json.loads((Path(run_root)/'status.json').read_text(encoding='utf-8'))
    if status['stage'] in ('failed','stopped','cancelled'):
        raise RuntimeError(f'Training ended with {status["stage"]}; will not reopen its W&B run')
    return status['stage']=='complete'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--capture-only',action='store_true',help='Collect local history; no network writes')
    parser.add_argument('--upload-only',action='store_true',help='Wait for a separate capture worker, then append')
    args=parser.parse_args()
    if args.capture_only and args.upload_only:
        raise ValueError('Choose one worker mode')
    run_root,output=Path(args.run).resolve(),Path(args.output).resolve()
    workspace=Path(__file__).resolve().parents[1]
    if not run_root.is_relative_to(workspace) or not output.is_relative_to(workspace):
        raise ValueError('Paths must stay in the workspace')
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    started=time.monotonic()
    status_path=output/('upload_status.json' if args.upload_only else 'capture_status.json')
    def status(stage,**fields):
        save(status_path,dict(stage=stage,pid=os.getpid(),updated_at=datetime.now().astimezone().isoformat(),**fields))
        print(stage,fields,flush=True)
    def timeout():
        if time.monotonic()-started>10800:
            raise TimeoutError('Three-hour wait exceeded')
    try:
        if not args.upload_only:
            status('capturing')
            shutil.copy2(__file__,output/'backfill-best-model-4d.py')
            known={}
            while True:
                timeout()
                done=completed(run_root)
                try:
                    with (run_root/'training/metrics.csv').open(encoding='utf-8',newline='') as handle:
                        history=best_history(list(csv.DictReader(handle)))
                except (ValueError,FileNotFoundError,KeyError,TypeError):
                    if done:
                        raise
                    time.sleep(3); continue
                for epoch in {row['checkpoint_epoch'] for row in history}:
                    if epoch not in known:
                        paths=paths_at(run_root/'training/diagnostics'/f'epoch_{epoch:04d}')
                        if paths:
                            known[epoch]=paths
                if history:
                    epoch=history[-1]['checkpoint_epoch']
                    if epoch not in known:
                        content,saved=read_shared_checkpoint(run_root/'training/best.ckpt')
                        if saved['epoch']==epoch:
                            archived=output/f'checkpoint_{epoch:04d}.ckpt'
                            if not archived.exists():
                                archived.write_bytes(content)
                            from seismic_inversion.fourd.engine import load_model
                            from seismic_inversion.fourd.data import PairedData
                            from seismic_inversion.fourd.tracking import render_diagnostics
                            model,saved=load_model(archived,'cpu')
                            data=PairedData(saved['config'],normalization=saved['normalization'])
                            options=saved['config'].get('wandb',{})
                            known[epoch]=render_diagnostics(model,data,output/f'checkpoint_{epoch:04d}',epoch,
                                options.get('section_max_traces',256),options.get('section_y'))
                            del data,model,saved,content
                entries=[]
                for row in history:
                    paths=known.get(row['checkpoint_epoch'])
                    entries.append(dict(**row,paths={k:str(p) for k,p in paths.items()} if paths else None))
                save(output/'history.json',entries)
                if done:
                    missing=[r['observed_epoch'] for r in entries if not r['paths']]
                    status('complete',epochs=len(entries),missing_historical_images=missing)
                    break
                time.sleep(10)
            if args.capture_only:
                return 0
        else:
            status('waiting_capture')
            while True:
                timeout()
                capture=output/'capture_status.json'
                if capture.exists():
                    capture=json.loads(capture.read_text(encoding='utf-8'))
                    if capture['stage']=='failed':
                        raise RuntimeError('Capture worker failed')
                    if capture['stage']=='complete':
                        break
                time.sleep(10)
        if not completed(run_root):
            raise RuntimeError('Refusing concurrent W&B writers: original run is not closed')
        entries=json.loads((output/'history.json').read_text(encoding='utf-8'))
        info=json.loads((run_root/'training/wandb_run.json').read_text(encoding='utf-8'))
        import wandb
        status('uploading',run_id=info['id'])
        cache={}; uploaded=[]
        with wandb.init(entity=info['entity'],project=info['project'],id=info['id'],resume='must',
            dir=str(output),mode='online',save_code=False,
            settings=wandb.Settings(disable_git=True,disable_code=True)) as run:
            define_best_metrics(run)
            for row in entries:
                if not row['paths']:
                    continue
                epoch=row['checkpoint_epoch']
                if epoch not in cache:
                    cache[epoch]=best_media(row['paths'],epoch)
                log_best_media(run,cache[epoch],row['observed_epoch'],epoch,row['validation_loss'],
                               next(iter(Path(p) for p in row['paths'].values())).parent)
                uploaded.append(row['observed_epoch'])
            run.summary.update({'best_model/history_backfilled':True,'best_model/logged_epochs':len(uploaded),
                'best_model/missing_historical_epochs':[r['observed_epoch'] for r in entries if not r['paths']]})
        status('complete',run_id=info['id'],uploaded_epochs=uploaded,
               missing_historical_epochs=[r['observed_epoch'] for r in entries if not r['paths']])
        return 0
    except Exception as exc:
        status('failed',error=f'{type(exc).__name__}: {exc}')
        (output/('upload_failure.txt' if args.upload_only else 'capture_failure.txt')).write_text(traceback.format_exc(),encoding='utf-8')
        raise


if __name__=='__main__':
    raise SystemExit(main())
