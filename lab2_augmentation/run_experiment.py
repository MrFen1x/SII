"""Run both experiments from this lab's directory, independent of caller cwd."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description='Полный эксперимент второй лабораторной')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs должна быть положительной')
    root = Path(__file__).resolve().parent
    common = ['--epochs', str(args.epochs), '--seed', str(args.seed)]
    commands = [
        ['train.py', *common, '--output-dir', 'outputs/baseline'],
        ['train.py', *common, '--augment', '--augmentation-strength', '0.4',
         '--output-dir', 'outputs/augmented_mild'],
        ['compare.py'],
    ]
    for command in commands:
        subprocess.run([sys.executable, *command], cwd=root, check=True)


if __name__ == '__main__':
    main()
