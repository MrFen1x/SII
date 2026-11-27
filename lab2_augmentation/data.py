"""Fashion-MNIST: explicit download step and strictly local IDX loading."""
import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

CLASSES = ['Футболка', 'Брюки', 'Свитер', 'Платье', 'Пальто',
           'Сандалии', 'Рубашка', 'Кроссовки', 'Сумка', 'Ботинки']
FILES = {
    'train-images-idx3-ubyte.gz': '8d4fb7e6c68d591d4c3dfef9ec88bf0d',
    'train-labels-idx1-ubyte.gz': '25c81989df183df01b3e8a0aad5dffbe',
    't10k-images-idx3-ubyte.gz': 'bef4ecab320f06d8554ea6380940ec79',
    't10k-labels-idx1-ubyte.gz': 'bb300cfdad3c16e7a12a480ee83cd310',
}
BASE_URL = 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'


def download(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        path = root / name
        if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == checksum:
            print(f'Уже на диске: {path}', flush=True)
            continue
        print(f'Загрузка {name}...', flush=True)
        temporary = path.with_suffix('.part')
        try:
            with urllib.request.urlopen(BASE_URL + name, timeout=120) as response:
                with temporary.open('wb') as target:
                    while chunk := response.read(1024 * 1024):
                        target.write(chunk)
            if hashlib.md5(temporary.read_bytes()).hexdigest() != checksum:
                raise ValueError(f'Неверная контрольная сумма: {name}')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_dataset(root, train=True):
    """Read local gzip/IDX files. This function never accesses the network."""
    prefix = 'train' if train else 't10k'
    paths = [Path(root) / f'{prefix}-{kind}-idx{dim}-ubyte.gz'
             for kind, dim in [('images', 3), ('labels', 1)]]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError(
            f'Нет локальных файлов в {root}. Выполните python prepare_data.py '
            f'--data-dir "{root}" или скопируйте туда четыре файла Fashion-MNIST.')
    with gzip.open(paths[0], 'rb') as stream:
        magic, count, rows, cols = struct.unpack('>IIII', stream.read(16))
        pixels = np.frombuffer(stream.read(), dtype=np.uint8).copy()
    with gzip.open(paths[1], 'rb') as stream:
        label_magic, label_count = struct.unpack('>II', stream.read(8))
        labels = np.frombuffer(stream.read(), dtype=np.uint8).copy()
    if (magic != 2051 or label_magic != 2049 or (rows, cols) != (28, 28)
            or count != label_count or pixels.size != count * 784
            or labels.size != count or count == 0 or np.any(labels > 9)):
        raise ValueError('Поврежденные файлы IDX или неподходящий формат данных.')
    # Fixed scaling requires no statistics from validation/test data.
    images = torch.from_numpy(pixels.reshape(count, 1, 28, 28)).float() / 255.0
    return TensorDataset(images, torch.from_numpy(labels).long())
