"""Run a budgeted regional experiment with durable logs, status and code snapshot."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import yaml
import seismic_inversion.fourd
from seismic_inversion.fourd.engine import train, infer
from seismic_inversion.fourd.tracking import Tracker


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, text):
        self.terminal.write(text)
        self.log.write(text)
        self.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True, help='New experiment root')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    root = Path(args.output).resolve()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    keys = ('pair',) if config['data'].get('pair') else ('baseline', 'monitor')
    for key in keys:
        config['data'][key] = str(Path(config['data'][key]).resolve())
    root.mkdir(parents=True, exist_ok=False)
    (root/'requested_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    shutil.copytree(Path(seismic_inversion.fourd.__file__).parent, root/'source_snapshot'/'fourd',
                    ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(__file__, root/'source_snapshot'/Path(__file__).name)
    started = time.monotonic()
    status = {'pid': os.getpid(), 'started_at': datetime.now().astimezone().isoformat(),
              'device': args.device, 'max_training_minutes': config['training']['max_minutes']}

    def update(stage, **values):
        status.update(stage=stage, elapsed_s=time.monotonic()-started,
                      updated_at=datetime.now().astimezone().isoformat(), **values)
        temporary = root/'status.tmp'
        temporary.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding='utf-8')
        os.replace(temporary, root/'status.json')

    with (root/'execution.log').open('x', encoding='utf-8', buffering=1) as log, \
         redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
        try:
            update('training')
            print(f'Experiment: {root}', flush=True)
            with Tracker(config) as tracking:
                checkpoint = train(config, root/'training', args.device, tracker=tracking)
                update('inference', checkpoint=str(checkpoint))
                infer(checkpoint, root/'prediction', args.device, batch_size=config['training']['seismic_batch'])
                tracking.metrics('regional_inference', json.loads((root/'prediction/metrics.json').read_text()))
            update('complete', completed_at=datetime.now().astimezone().isoformat())
            print(f'Completed: {root}', flush=True)
        except Exception as exc:
            update('failed', error=f'{type(exc).__name__}: {exc}')
            traceback.print_exc()
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
