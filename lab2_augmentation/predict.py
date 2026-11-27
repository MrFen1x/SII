"""Classify a local image with the trained model and save its class probabilities."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from model import FashionCNN


def main():
    parser = argparse.ArgumentParser(description='Классификация локального изображения одежды')
    parser.add_argument('image', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=Path('outputs/best_model.pt'))
    parser.add_argument('--output', type=Path, default=Path('outputs/single_prediction.png'))
    parser.add_argument('--invert', action='store_true', help='Для темного объекта на светлом фоне')
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = FashionCNN()
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    with Image.open(args.image) as source:
        image = ImageOps.grayscale(ImageOps.exif_transpose(source))
        if args.invert:
            image = ImageOps.invert(image)
        image = ImageOps.pad(image, (28, 28), method=Image.Resampling.LANCZOS, color=0)
    tensor = torch.from_numpy(np.array(image, dtype=np.float32) / 255)[None, None]
    with torch.inference_mode():
        probability = model(tensor).softmax(1)[0].numpy()
    classes = checkpoint['classes']
    selected = int(probability.argmax())
    print(f'{classes[selected]}: {probability[selected]:.2%}')
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(image, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title(f'Ответ: {classes[selected]}')
    axes[0].axis('off')
    axes[1].barh(classes, probability)
    axes[1].set(xlim=(0, 1), xlabel='Вероятность softmax', title='Распределение по классам')
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
