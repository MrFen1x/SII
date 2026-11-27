"""Read original VDD.zip from disk and preserve the archive's official split."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from dataset import CLASSES, IGNORE


def letterbox(image, size, is_mask=False):
    width, height = image.size
    ratio = min(size / width, size / height)
    resized = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    offset = ((size - resized[0]) // 2, (size - resized[1]) // 2)
    canvas = Image.new('L' if is_mask else 'RGB', (size, size), IGNORE if is_mask else (0, 0, 0))
    canvas.paste(image.resize(resized, Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR), offset)
    return canvas, (*offset, *resized)


def main():
    parser = argparse.ArgumentParser(description='Подготовка локального архива VDD')
    parser.add_argument('--archive', type=Path, default=Path('data/raw/VDD.zip'))
    parser.add_argument('--output-dir', type=Path, default=Path('data/processed'))
    parser.add_argument('--size', type=int, default=256)
    args = parser.parse_args()
    if args.size < 32 or args.size % 8:
        parser.error('size должна быть не меньше 32 и кратна 8')
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    records, counts, fixes = [], np.zeros(7, dtype=np.int64), []
    image_hashes = {}
    with zipfile.ZipFile(args.archive) as archive:
        names = set(archive.namelist())
        metadata = [n for n in names if n.endswith('/metadata/train.txt')]
        if len(metadata) != 1:
            raise ValueError('Не найден единственный metadata/train.txt')
        prefix = metadata[0].split('metadata/')[0]
        for split in ['train', 'val', 'test']:
            pairs = archive.read(prefix + f'metadata/{split}.txt').decode('utf-8-sig').splitlines()
            for line in pairs:
                if not line.strip():
                    continue
                image_name, mask_name = line.strip().split()
                image_path, mask_path = prefix + image_name, prefix + mask_name
                if mask_path not in names:
                    # Official test.txt has .JPG masks, while archive stores .png.
                    candidate = str(Path(mask_path).with_suffix('.png')).replace('\\', '/')
                    if candidate not in names:
                        raise FileNotFoundError(mask_path)
                    fixes.append(dict(listed=mask_path, actual=candidate))
                    mask_path = candidate
                image_bytes, mask_bytes = archive.read(image_path), archive.read(mask_path)
                image_digest = hashlib.sha256(image_bytes).hexdigest()
                if image_digest in image_hashes:
                    raise ValueError(f'Повтор изображения: {image_path}, {image_hashes[image_digest]}')
                image_hashes[image_digest] = image_path
                with Image.open(io.BytesIO(image_bytes)) as source:
                    image = source.convert('RGB')
                with Image.open(io.BytesIO(mask_bytes)) as source:
                    if source.mode not in ('L', 'P'):
                        raise ValueError(f'Ожидалась индексная маска: {mask_path}')
                    mask = Image.fromarray(np.array(source, dtype=np.uint8))
                if image.size != mask.size:
                    raise ValueError(f'Размеры не совпадают: {image_path}')
                labels = np.asarray(mask)
                if not np.isin(labels, list(range(7)) + [IGNORE]).all():
                    raise ValueError(f'Неизвестные классы: {mask_path}, {np.unique(labels)}')
                original_size = image.size
                image, box = letterbox(image, args.size)
                mask, _ = letterbox(mask, args.size, is_mask=True)
                stem = Path(image_name).stem
                destination = output / split
                (destination / 'images').mkdir(parents=True, exist_ok=True)
                (destination / 'masks').mkdir(parents=True, exist_ok=True)
                image.save(destination / 'images' / f'{stem}.png')
                mask.save(destination / 'masks' / f'{stem}.png')
                if split == 'train':
                    values = np.asarray(mask)
                    counts += np.bincount(values[values != IGNORE], minlength=7)
                records.append(dict(split=split, image=f'{split}/images/{stem}.png',
                                    mask=f'{split}/masks/{stem}.png', original_size=original_size,
                                    content_box=box, source=image_path, image_sha256=image_digest))
            print(f'{split}: {sum(r["split"] == split for r in records)}', flush=True)
    manifest = dict(dataset='RussRobin/VDD', size=args.size, classes=CLASSES,
                    train_pixel_counts=counts.tolist(), fixed_mask_paths=fixes, records=records)
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Готово: {output.resolve()}; исправлено путей: {len(fixes)}', flush=True)


if __name__ == '__main__':
    main()
