"""Compare two completed experiments with the same training configuration."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description='Сравнение обучения с аугментацией и без нее')
    parser.add_argument('--baseline', type=Path, default=Path('outputs/baseline'))
    parser.add_argument('--augmented', type=Path, default=Path('outputs/augmented_mild'))
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/comparison'))
    args = parser.parse_args()
    runs = [json.loads((root / 'metrics.json').read_text(encoding='utf-8'))
            for root in (args.baseline, args.augmented)]
    if runs[0]['config'].get('augment', False) or not runs[1]['config'].get('augment', False):
        raise ValueError('Ожидаются baseline без аугментации и augmented с аугментацией')
    for key in ('epochs', 'batch_size', 'lr', 'seed', 'device', 'threads'):
        if runs[0]['config'][key] != runs[1]['config'][key]:
            raise ValueError(f'Разные параметры экспериментов: {key}')
    with np.load(args.baseline / 'split_indices.npz') as a, np.load(args.augmented / 'split_indices.npz') as b:
        if not all(np.array_equal(a[key], b[key]) for key in ('train', 'validation')):
            raise ValueError('Разбиения данных не совпадают')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = ['Без аугментации', 'С аугментацией']
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for root, name in zip((args.baseline, args.augmented), names):
        history = json.loads((root / 'history.json').read_text(encoding='utf-8'))
        for ax, metric, title in zip(axes[:2], ['val_loss', 'val_accuracy'],
                                     ['Потери на валидации', 'Accuracy на валидации']):
            ax.plot([row['epoch'] for row in history], [row[metric] for row in history],
                    marker='o', label=name)
            ax.set(title=title, xlabel='Эпоха')
            ax.legend()
            ax.grid(alpha=0.25)
    bars = axes[2].bar(names, [run['test_accuracy'] * 100 for run in runs], color=['gray', 'seagreen'])
    axes[2].bar_label(bars, fmt='%.2f%%')
    axes[2].set(title='Точность на тесте', ylabel='Accuracy, %', ylim=(0, 100))
    fig.tight_layout()
    fig.savefig(args.output_dir / 'comparison.png', dpi=160)
    plt.close(fig)
    delta = (runs[1]['test_accuracy'] - runs[0]['test_accuracy']) * 100
    summary = dict(baseline=runs[0], augmented=runs[1], accuracy_change_percentage_points=delta)
    (args.output_dir / 'comparison.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Без аугментации: {runs[0]["test_accuracy"]:.2%}; '
          f'с аугментацией: {runs[1]["test_accuracy"]:.2%}; изменение: {delta:+.2f} п.п.')


if __name__ == '__main__':
    main()
