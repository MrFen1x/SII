"""Scientific figures saved as standalone PNGs, without a GUI."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from dataset import CLASSES, PALETTE, IGNORE


def colorize(mask):
    result = np.zeros((*mask.shape, 3), dtype=np.uint8)
    valid = mask != IGNORE
    result[valid] = PALETTE[mask[valid]]
    return result


def examples(images, targets, predictions, path):
    count = len(images)
    fig, axes = plt.subplots(count, 4, figsize=(13, 3 * count), squeeze=False)
    for i, (image, target, predicted) in enumerate(zip(images, targets, predictions)):
        original = np.asarray(image).transpose(1, 2, 0)
        prediction = np.array(predicted, copy=True)
        if target is not None:
            prediction[np.asarray(target) == IGNORE] = IGNORE
        color = colorize(prediction)
        overlay = original.copy()
        valid = prediction != IGNORE
        overlay[valid] = original[valid] * 0.6 + color[valid] / 255 * 0.4
        panels = [original, colorize(np.asarray(target)) if target is not None else np.zeros_like(color), color, overlay]
        titles = ['Изображение', 'Истинная маска' if target is not None else 'Разметка не предоставлена',
                  'Предсказание', 'Наложение']
        for ax, panel, title in zip(axes[i], panels, titles):
            ax.imshow(panel)
            ax.set_title(title)
            ax.axis('off')
    fig.legend(handles=[Patch(color=c / 255, label=n) for c, n in zip(PALETTE, CLASSES)],
               loc='lower center', ncol=4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def history_plot(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = [row['epoch'] for row in history]
    for key, name in [('train_loss', 'Обучение'), ('val_loss', 'Валидация')]:
        axes[0].plot(epochs, [row[key] for row in history], label=name)
    axes[1].plot(epochs, [row['val_miou'] for row in history], label='Валидация')
    axes[0].set(title='Cross-entropy', xlabel='Эпоха')
    axes[1].set(title='mIoU', xlabel='Эпоха', ylim=(0, 1))
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def class_plot(metrics, path):
    fig, ax = plt.subplots(figsize=(10, 5))
    values = [row['iou'] if row['iou'] is not None else 0 for row in metrics['per_class']]
    bars = ax.bar(CLASSES, values, color=PALETTE / 255)
    ax.bar_label(bars, fmt='%.3f')
    ax.set(ylim=(0, 1.05), ylabel='IoU', title='IoU по классам на тестовой выборке')
    plt.setp(ax.get_xticklabels(), rotation=20, ha='right')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
