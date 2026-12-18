"""Run with this repository's src on PYTHONPATH; outputs are never overwritten."""
import argparse
from pathlib import Path
import yaml
from seismic_inversion.fourd.synthetic import make_example
from seismic_inversion.fourd.engine import train, infer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--criterion', choices=['mae', 'mse'], default='mae')
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    config = make_example(root/'fixture')
    config['training']['criterion'] = args.criterion
    (root/'fixture_config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    checkpoint = train(config, root/'training', args.device)
    infer(checkpoint, root/'inference', args.device, batch_size=3)
    print(f'Completed {args.device}/{args.criterion}: {root.resolve()}')


if __name__ == '__main__':
    main()
