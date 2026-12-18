"""Separate W&B media stream for the validation-selected model at each epoch."""
import json
from pathlib import Path
import numpy as np


def define_best_metrics(run):
    # A dedicated axis also allows appending historical observations after a run
    # finishes, without rewinding the original training epoch/global step.
    run.define_metric('best_model_observed_epoch')
    run.define_metric('best_model/*', step_metric='best_model_observed_epoch')


def best_media(paths, checkpoint_epoch):
    import wandb
    return {name:wandb.Image(str(path),caption=(
        f'Melhor checkpoint de validação: época {checkpoint_epoch}; X-TWT; sem labels de teste'))
        for name,path in paths.items()}


def log_best_media(run, media, observed_epoch, checkpoint_epoch, validation_loss, directory):
    if checkpoint_epoch > observed_epoch:
        raise ValueError('Cannot log a future checkpoint as the best model of an earlier epoch')
    stats_path = Path(directory)/'shift_statistics.json'
    statistics = json.loads(stats_path.read_text(encoding='utf-8')) if stats_path.exists() else {}
    payload = dict(best_model_observed_epoch=int(observed_epoch))
    payload.update({'best_model/checkpoint_epoch':int(checkpoint_epoch),
                    'best_model/validation_loss':float(validation_loss),
                    **{f'best_model/{name}':value for name,value in media.items()},
                    **{f'best_model/shift/{key}':float(value) for key,value in statistics.items()
                       if isinstance(value,(int,float)) and np.isfinite(value)}})
    run.log(payload)


def best_history(rows):
    """Prefix minimum, strict improvements; equal losses keep the first epoch."""
    best, best_epoch = float('inf'),0
    result = []
    for row in rows:
        epoch, loss = int(row['epoch']),float(row['validation_loss'])
        if not np.isfinite(loss) or epoch != len(result)+1:
            raise ValueError('Need consecutive epochs with finite validation losses')
        if loss < best:
            best,best_epoch = loss,epoch
        result.append(dict(observed_epoch=epoch,checkpoint_epoch=best_epoch,validation_loss=best))
    return result
