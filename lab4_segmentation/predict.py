"""Segment a local RGB image using saved U-Net weights."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from dataset import IGNORE
from model import UNet
from prepare_data import letterbox
from visualize import colorize, examples


def main():
    parser = argparse.ArgumentParser(description='Сегментация локального изображения')
    parser.add_argument('image', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=Path('outputs/best_model.pt'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/inference'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = UNet(base=checkpoint['base'])
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    with Image.open(args.image) as source:
        source = ImageOps.exif_transpose(source).convert('RGB')
        original_size = source.size
        image, (left, top, width, height) = letterbox(source, checkpoint['size'])
    x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255
    with torch.inference_mode():
        prediction = model(torch.from_numpy(x)[None]).argmax(1)[0].numpy().astype(np.uint8)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Restore geometry, but the model still predicts at its training resolution.
    mask = Image.fromarray(prediction[top:top + height, left:left + width]).resize(original_size, Image.Resampling.NEAREST)
    mask.save(args.output_dir / 'mask_ids.png')
    Image.fromarray(colorize(np.asarray(mask))).save(args.output_dir / 'mask_color.png')
    valid = np.full_like(prediction, IGNORE)
    valid[top:top + height, left:left + width] = prediction[top:top + height, left:left + width]
    # No ground-truth panel for an arbitrary input image.
    examples([x], [None], [valid], args.output_dir / 'prediction.png')
    print(f'Результаты: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
