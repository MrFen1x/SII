"""Offline VDD training, validation selection, and one final held-out test."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import CLASSES, IGNORE, VDDDataset
from metrics import summarize, update_confusion
from model import UNet
from visualize import examples, history_plot, class_plot


def epoch(model, loader, device, weights, optimizer=None):
    model.train(optimizer is not None)
    matrix = torch.zeros(7, 7, dtype=torch.long, device=device)
    numerator, denominator = 0.0, 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            valid = y != IGNORE
            if not valid.any():
                continue
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss_sum = F.cross_entropy(logits, y, weight=weights, ignore_index=IGNORE, reduction='sum')
            weight_sum = weights[y[valid]].sum()
            loss = loss_sum / weight_sum
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            numerator += loss_sum.item()
            denominator += weight_sum.item()
            update_confusion(matrix, logits.detach().argmax(1), y)
    if denominator == 0:
        raise ValueError('Выборка не содержит размеченных пикселей')
    result = summarize(matrix.cpu().numpy())
    result['loss'] = numerator / denominator
    return result, matrix.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description='U-Net: сегментация изображений с БПЛА')
    parser.add_argument('--data-dir', type=Path, default=Path('data/processed'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--base', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--no-augment', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.base, args.threads) < 1 or args.lr <= 0 or args.base % 4:
        parser.error('Числовые параметры должны быть положительными; base должна быть кратна 4')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.data_dir / 'manifest.json').read_text(encoding='utf-8'))
    train = VDDDataset(args.data_dir, 'train', augment=not args.no_augment)
    val = VDDDataset(args.data_dir, 'val')
    test = VDDDataset(args.data_dir, 'test')
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val, batch_size=args.batch_size)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    # Class weights depend only on TRAIN labels, never on val/test.
    counts = torch.tensor(manifest['train_pixel_counts'], dtype=torch.float32)
    frequency = counts / counts.sum()
    weights = (1 / torch.sqrt(frequency.clamp_min(0.01))).clamp_max(10)
    weights = (weights / weights.mean()).to(device)
    model = UNet(base=args.base).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    print(f'{device}; train={len(train)}, val={len(val)}, test={len(test)}; '
          f'parameters={sum(p.numel() for p in model.parameters())}', flush=True)
    history, best = [], -1.0
    start = time.perf_counter()
    for number in range(1, args.epochs + 1):
        trained, _ = epoch(model, train_loader, device, weights, optimizer)
        validated, _ = epoch(model, val_loader, device, weights)
        history.append(dict(epoch=number, train_loss=trained['loss'], val_loss=validated['loss'],
                            train_miou=trained['miou'], val_miou=validated['miou']))
        print(f'Epoch {number}/{args.epochs}: loss={trained["loss"]:.4f}, '
              f'val_loss={validated["loss"]:.4f}, val_mIoU={validated["miou"]:.4f}', flush=True)
        if validated['miou'] > best:
            best = validated['miou']
            torch.save(dict(model_state=model.state_dict(), base=args.base, classes=CLASSES,
                            size=manifest['size'], epoch=number, val_miou=best, config=config,
                            class_weights=weights.cpu().tolist()), output / 'best_model.pt')
        scheduler.step()
        (output / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    checkpoint = torch.load(output / 'best_model.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state'])
    result, matrix = epoch(model, test_loader, device, weights)
    result.update(best_epoch=checkpoint['epoch'], best_val_miou=best, config=config,
                  class_weights=weights.cpu().tolist(), training_seconds=time.perf_counter() - start,
                  train_size=len(train), validation_size=len(val), test_size=len(test),
                  torch_version=str(torch.__version__), device=str(device))
    (output / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    np.save(output / 'confusion_matrix.npy', matrix)
    prediction_dir = output / 'test_masks'
    prediction_dir.mkdir(exist_ok=True)
    selected = set(np.random.default_rng(args.seed).choice(len(test), min(6, len(test)), replace=False).tolist())
    shown = []
    from PIL import Image
    # Save every test prediction; visualize a fixed random sample, no cherry-picking.
    model.eval()
    with torch.inference_mode():
        for i in range(len(test)):
            x, y = test[i]
            p = model(x[None].to(device)).argmax(1)[0].cpu().numpy().astype(np.uint8)
            p[y.numpy() == IGNORE] = IGNORE
            Image.fromarray(p).save(prediction_dir / Path(test.records[i]['mask']).name)
            if i in selected:
                shown.append((x.numpy(), y.numpy(), p))
    examples(*zip(*shown), output / 'predictions.png')
    history_plot(history, output / 'learning_curves.png')
    class_plot(result, output / 'class_iou.png')
    print(f'Test mIoU={result["miou"]:.4f}; Dice={result["macro_dice"]:.4f}; '
          f'pixel accuracy={result["pixel_accuracy"]:.4f}; best epoch={result["best_epoch"]}', flush=True)


if __name__ == '__main__':
    main()
