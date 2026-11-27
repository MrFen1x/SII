"""Optional, one-time online preparation. Training itself works offline."""
import argparse
from data import download

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Сохранить Fashion-MNIST на диск')
    parser.add_argument('--data-dir', default='data/fashion-mnist')
    args = parser.parse_args()
    download(args.data_dir)
