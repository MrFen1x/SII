"""Strictly local loading of prepared VDD image/mask pairs."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

CLASSES = ['Прочее', 'Стены', 'Дороги', 'Растительность', 'Транспорт', 'Крыши', 'Вода']
# Display palette only; labels are original integer IDs, not RGB colors.
PALETTE = np.array([[60, 60, 60], [160, 70, 70], [150, 100, 190],
                    [40, 160, 60], [245, 190, 40], [220, 100, 40], [30, 120, 240]], dtype=np.uint8)
IGNORE = 255


class VDDDataset(Dataset):
    def __init__(self, root, split, augment=False):
        self.root = Path(root)
        metadata = json.loads((self.root / 'manifest.json').read_text(encoding='utf-8'))
        self.records = [row for row in metadata['records'] if row['split'] == split]
        if not self.records:
            raise ValueError(f'Пустая выборка: {split}')
        if augment and split != 'train':
            raise ValueError('Аугментация разрешена только для train')
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.root / record['image']) as source:
            image = source.convert('RGB')
        with Image.open(self.root / record['mask']) as source:
            mask = source.copy()
        if self.augment:
            # Identical spatial transforms are applied to image AND mask.
            if torch.rand(()).item() < 0.5:
                image, mask = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if torch.rand(()).item() < 0.5:
                image, mask = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM), mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            turns = int(torch.randint(0, 4, ()).item())
            if turns:
                operation = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                             Image.Transpose.ROTATE_270][turns]
                image, mask = image.transpose(operation), mask.transpose(operation)
            image = ImageEnhance.Brightness(image).enhance(0.85 + torch.rand(()).item() * 0.3)
            image = ImageEnhance.Contrast(image).enhance(0.85 + torch.rand(()).item() * 0.3)
        x = torch.from_numpy(np.array(image, dtype=np.float32).transpose(2, 0, 1).copy()) / 255
        y = torch.from_numpy(np.array(mask, dtype=np.int64).copy())
        if not torch.all((y < len(CLASSES)) | (y == IGNORE)):
            raise ValueError(f'Недопустимые метки в {record["mask"]}')
        return x, y
