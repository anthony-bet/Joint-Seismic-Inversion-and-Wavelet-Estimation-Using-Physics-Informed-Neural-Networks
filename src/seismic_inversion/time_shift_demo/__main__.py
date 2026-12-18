import argparse
import os

parser = argparse.ArgumentParser(description='Laboratório sintético de time shift e seu delta')
parser.add_argument('--snapshot', help='Renderizar a interface sem abrir uma janela e salvar PNG novo')
args = parser.parse_args()
if args.snapshot:
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
from .app import run

raise SystemExit(run(args.snapshot))
