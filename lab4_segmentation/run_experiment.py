"""Prepare a local archive and train from this lab directory."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description='Полный запуск лабораторной по сегментации')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for command in [
        ['prepare_data.py', '--size', str(args.size)],
        ['train.py', '--epochs', str(args.epochs), '--batch-size', str(args.batch_size)],
        ['make_report.py'],
    ]:
        subprocess.run([sys.executable, *command], cwd=root, check=True)


if __name__ == '__main__':
    main()
