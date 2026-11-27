"""Save figures without requiring a graphical desktop."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from data import CLASSES


def plot_augmentation(original, augmented, path):
    fig, axes = plt.subplots(2, len(original), figsize=(14, 4))
    for column in range(len(original)):
        for row, batch in enumerate((original, augmented)):
            axes[row, column].imshow(batch[column].squeeze().cpu().numpy(),
                                     cmap='gray', vmin=0, vmax=1)
            axes[row, column].axis('off')
    fig.suptitle('Верхний ряд — оригиналы; нижний — случайная аугментация')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_history(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = [row['epoch'] for row in history]
    for ax, metric, title in zip(axes, ['loss', 'accuracy'], ['Функция потерь', 'Доля верных ответов']):
        for split, label in [('train', 'Обучение'), ('val', 'Валидация')]:
            ax.plot(epochs, [row[f'{split}_{metric}'] for row in history], marker='o', label=label)
        ax.set(title=title, xlabel='Эпоха')
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion(matrix, path):
    fig, ax = plt.subplots(figsize=(10, 9))
    image = ax.imshow(matrix, cmap='Blues')
    fig.colorbar(image, ax=ax, label='Количество изображений')
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES,
           yticklabels=CLASSES, xlabel='Предсказанный класс', ylabel='Истинный класс',
           title='Матрица ошибок на тестовой выборке')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                    color='white' if matrix[i, j] > matrix.max() / 2 else 'black', fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_examples(dataset, labels, predictions, confidences, path, errors_only=False, seed=42):
    indices = np.flatnonzero(labels != predictions) if errors_only else np.arange(len(labels))
    chosen = np.random.default_rng(seed).choice(indices, min(16, len(indices)), replace=False)
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for ax in axes.flat:
        ax.axis('off')
    for ax, index in zip(axes.flat, chosen):
        ax.imshow(dataset[int(index)][0].squeeze().numpy(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'Верно: {CLASSES[labels[index]]}\n'
                     f'Ответ: {CLASSES[predictions[index]]}\n'
                     f'p = {confidences[index]:.1%}', fontsize=10,
                     color='green' if labels[index] == predictions[index] else 'crimson')
    title = 'Ошибки классификации' if errors_only else 'Примеры классификации'
    if len(chosen) == 0:
        title += ': ошибок нет'
    fig.suptitle(title, fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=160)
    plt.close(fig)
