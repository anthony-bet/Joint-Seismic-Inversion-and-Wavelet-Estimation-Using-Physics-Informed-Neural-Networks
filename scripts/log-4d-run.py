"""Backfill a locally recorded run to W&B, without retraining or scoring test labels."""
import argparse
import csv
import json
from pathlib import Path
import torch
from seismic_inversion.fourd.data import PairedData
from seismic_inversion.fourd.engine import load_model
from seismic_inversion.fourd.tracking import Tracker, flatten_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=['online', 'offline'], default='online')
    parser.add_argument('--entity', default='anthony-bet-universidade-federal-de-santa-catarina')
    parser.add_argument('--project', default='4d-pinn-seismic-inversion')
    args = parser.parse_args()
    root, output = Path(args.experiment), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    model, saved = load_model(root/'training/best.ckpt', 'cpu')
    torch.set_num_threads(1)
    config = saved['config']
    config['wandb'] = dict(enabled=True, mode=args.mode, entity=args.entity, project=args.project,
                           name=root.name+'_interrupted', section_max_traces=256)
    data = PairedData(config, normalization=saved['normalization'])
    with (root/'training/metrics.csv').open(encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    with Tracker(config) as tracker:
        tracker.start(output)
        for row in rows:
            tracker.log_epoch(row)
        tracker.summary({'interrupted_by_user': True, 'last_completed_epoch': int(rows[-1]['epoch']),
                         'best_epoch': saved['epoch'], 'best_validation_loss': saved['best_validation_loss'],
                         'history_source': 'backfilled from local metrics.csv; no new optimization',
                         **{'validation_best/'+k: v for k, v in
                            flatten_metrics(saved['validation']).items()}})
        tracker.images(model, data, saved['epoch'], label='preserved_best_checkpoint', force=True)
    print((output/'wandb_run.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
