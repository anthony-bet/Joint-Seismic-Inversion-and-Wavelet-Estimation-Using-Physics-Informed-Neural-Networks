import argparse
from pathlib import Path
import yaml
from .engine import train, infer


def main():
    parser = argparse.ArgumentParser(description='4D Vp inversion with native-monitor registration')
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('train')
    fit.add_argument('--config', required=True)
    fit.add_argument('--output', required=True)
    fit.add_argument('--device', default='auto')
    predict = commands.add_parser('infer')
    predict.add_argument('--checkpoint', required=True)
    predict.add_argument('--output', required=True)
    predict.add_argument('--device', default='auto')
    predict.add_argument('--batch-size', type=int, default=32)
    predict.add_argument('--skip-plots', action='store_true')
    export = commands.add_parser('export-segy', help='Export completed inference on baseline SEG-Y geometry')
    export.add_argument('--prediction', required=True)
    export.add_argument('--output', help='New directory; default: PREDICTION/segy')
    args = parser.parse_args()
    if args.command == 'train':
        config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
        # Resolve data relative to the command's workspace, not a different installed project.
        keys = ('pair',) if config['data'].get('pair') else ('baseline', 'monitor')
        for key in keys:
            config['data'][key] = str(Path(config['data'][key]).resolve())
        train(config, args.output, args.device)
    elif args.command == 'infer':
        infer(args.checkpoint, args.output, args.device, args.batch_size, not args.skip_plots)
    else:
        from .segy_export import export_prediction_segy
        print(export_prediction_segy(args.prediction, args.output))


if __name__ == '__main__':
    main()
