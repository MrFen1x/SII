"""Train, select by validation loss, then evaluate once on the held-out test set."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from data import CLASSES, load_dataset
from model import FashionCNN
from augmentation import FashionAugment
from visualize import plot_confusion, plot_examples, plot_history, plot_augmentation


def run_epoch(model, loader, device, optimizer=None, augmentation=None):
    model.train(optimizer is not None)
    total_loss, correct, count = 0.0, 0, 0
    criterion = nn.CrossEntropyLoss()
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if optimizer is not None and augmentation is not None:
                images = augmentation(images)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            count += len(labels)
    return total_loss / count, correct / count


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    labels, predictions, confidences = [], [], []
    for images, target in loader:
        probability = model(images.to(device)).softmax(1).cpu()
        confidence, predicted = probability.max(1)
        labels.append(target.numpy())
        predictions.append(predicted.numpy())
        confidences.append(confidence.numpy())
    return tuple(np.concatenate(values) for values in (labels, predictions, confidences))


def main():
    parser = argparse.ArgumentParser(description='Обучение CNN на локальном Fashion-MNIST')
    parser.add_argument('--data-dir', default='data/fashion-mnist')
    parser.add_argument('--output-dir', default='outputs')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--augment', action='store_true',
                        help='Случайные отражения, повороты, сдвиги и масштабирование при обучении')
    parser.add_argument('--augmentation-strength', type=float, default=0.4,
                        help='Сила геометрических преобразований: от 0 до 1')
    args = parser.parse_args()
    if not 0 <= args.augmentation_strength <= 1:
        parser.error('augmentation-strength должна быть от 0 до 1')
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.lr <= 0:
        parser.error('epochs, batch-size, threads и lr должны быть положительными')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    full_train = load_dataset(args.data_dir, train=True)
    test = load_dataset(args.data_dir, train=False)
    # Stratified split, using only training labels; test never participates.
    rng = np.random.default_rng(args.seed)
    train_indices, val_indices = [], []
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(full_train.tensors[1].numpy() == label))
        count = max(1, round(len(indices) * 0.1))
        val_indices.extend(indices[:count].tolist())
        train_indices.extend(indices[count:].tolist())
    np.savez(output / 'split_indices.npz', train=train_indices, validation=val_indices)
    train_loader = DataLoader(Subset(full_train, train_indices), batch_size=args.batch_size,
                              shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(Subset(full_train, val_indices), batch_size=args.batch_size)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    print(f'Устройство: {device}; train={len(train_indices)}, val={len(val_indices)}, test={len(test)}', flush=True)
    model = FashionCNN().to(device)
    augmentation = FashionAugment(args.seed, args.augmentation_strength) if args.augment else None
    if args.augment:
        # Preview uses an independent generator and only training images.
        preview = full_train.tensors[0][train_indices[:8]]
        plot_augmentation(preview, FashionAugment(args.seed, args.augmentation_strength)(preview),
                          output / 'augmentation.png')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history, best_loss = [], float('inf')
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, device, optimizer, augmentation)
        val_loss, val_accuracy = run_epoch(model, val_loader, device)
        history.append(dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_accuracy,
                            val_loss=val_loss, val_accuracy=val_accuracy))
        print(f'Эпоха {epoch}/{args.epochs}: loss={train_loss:.4f}, accuracy={train_accuracy:.4f}; '
              f'val_loss={val_loss:.4f}, val_accuracy={val_accuracy:.4f}', flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(dict(model_state=model.state_dict(), classes=CLASSES, epoch=epoch,
                            config=vars(args), normalization='divide_by_255'), output / 'best_model.pt')
    checkpoint = torch.load(output / 'best_model.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state'])
    test_loss, test_accuracy = run_epoch(model, test_loader, device)
    labels, predictions, confidences = predict(model, test_loader, device)
    matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    tp = matrix.diagonal()
    precision = tp / np.maximum(matrix.sum(0), 1)
    recall = tp / np.maximum(matrix.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    metrics = dict(test_loss=test_loss, test_accuracy=test_accuracy, macro_f1=float(f1.mean()),
                   best_epoch=checkpoint['epoch'], train_size=len(train_indices),
                   validation_size=len(val_indices), test_size=len(test),
                   per_class=[dict(name=name, precision=float(precision[i]), recall=float(recall[i]),
                                   f1=float(f1[i]), support=int(matrix[i].sum()))
                              for i, name in enumerate(CLASSES)], config=vars(args),
                   torch_version=str(torch.__version__))
    for name, value in [('metrics.json', metrics), ('history.json', history)]:
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    with (output / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['test_index', 'true_label', 'predicted_label', 'confidence'])
        writer.writerows((i, int(y), int(p), float(c))
                         for i, (y, p, c) in enumerate(zip(labels, predictions, confidences)))
    np.save(output / 'confusion_matrix.npy', matrix)
    plot_history(history, output / 'learning_curves.png')
    plot_confusion(matrix, output / 'confusion_matrix.png')
    plot_examples(test, labels, predictions, confidences, output / 'predictions.png', seed=args.seed)
    plot_examples(test, labels, predictions, confidences, output / 'errors.png', errors_only=True, seed=args.seed)
    print(f'Test accuracy: {test_accuracy:.2%}; macro F1: {f1.mean():.4f}; '
          f'лучшая эпоха: {checkpoint["epoch"]}. Результаты: {output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
