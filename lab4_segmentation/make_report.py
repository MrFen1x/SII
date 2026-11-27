"""Generate a lab report strictly from saved measurements."""
import argparse
import json
from pathlib import Path
from model import UNet


def main():
    parser = argparse.ArgumentParser(description='Отчет по измеренным результатам U-Net')
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
    parser.add_argument('--report', type=Path, default=Path('EXPERIMENT.md'))
    args = parser.parse_args()
    metrics = json.loads((args.output_dir / 'metrics.json').read_text(encoding='utf-8'))
    history = json.loads((args.output_dir / 'history.json').read_text(encoding='utf-8'))
    config = metrics['config']
    manifest = json.loads((Path(config['data_dir']) / 'manifest.json').read_text(encoding='utf-8'))
    base = config['base']
    parameter_count = sum(p.numel() for p in UNet(base=base).parameters())
    ranked = sorted([row for row in metrics['per_class'] if row['iou'] is not None], key=lambda row: row['iou'])
    weakest, strongest = ranked[0], ranked[-1]
    rows = []
    for item in metrics['per_class']:
        iou = 'нет данных' if item['iou'] is None else f'{item["iou"]:.4f}'
        dice = 'нет данных' if item['dice'] is None else f'{item["dice"]:.4f}'
        rows.append(f'| {item["name"]} | {iou} | {dice} | {item["support"]} |')
    report = f'''# Лабораторная работа 4. Сегментация изображений с БПЛА

## Цель

Разработать модель семантической сегментации изображений с применением
в робототехнике: выделять на кадрах с дрона дороги, растительность, воду,
транспорт, стены и крыши. Каждый пиксель получает один из семи классов.

## Данные

Используется [VDD](https://huggingface.co/datasets/RussRobin/VDD),
[описание авторов](https://github.com/RussRobin/VDD),
[статья](https://arxiv.org/abs/2305.13608).
Данные загружены пользователем и читаются с локального диска.
Сохранено официальное разбиение архива: {metrics['train_size']} train,
{metrics['validation_size']} validation и {metrics['test_size']} test.
Опечатки расширения тестовых масок исправлены при подготовке с записью
в manifest.json. Точные байтовые дубликаты изображений проверены через SHA-256.

Изображения вписаны в квадрат {manifest['size']}×{manifest['size']} с сохранением пропорций.
Маски масштабированы методом ближайшего соседа, добавленные поля имеют ID 255.
Поля исключены из функции потерь и всех метрик. Статистика классов получена
только из обучающей выборки.

## Модель

U-Net с нуля: три уровня encoder ({base}, {base * 2}, {base * 4} канала), bottleneck ({base * 8} каналов),
decoder со skip connections. Блоки содержат две свертки 3×3, GroupNorm и ReLU.
Сеть выдает семь логитов для каждого пикселя. Параметров: {parameter_count}.

Аугментация {'отключена параметром --no-augment; предусмотрены' if config['no_augment'] else 'применяется только к train:'} парные горизонтальные и вертикальные
отражения и повороты на 90°, изменение яркости и контраста только изображения.
CrossEntropyLoss взвешена по частотам train-классов, оптимизатор AdamW,
косинусное уменьшение learning rate. Подробная формула весов приведена в train.py.

## Эксперимент

- Эпох: {len(history)}; batch size: {config['batch_size']}; seed: {config['seed']}.
- Начальный learning rate: {config['lr']}; устройство: {metrics['device']}.
- PyTorch: {metrics['torch_version']}.
- Лучшая эпоха: **{metrics['best_epoch']}**, выбрана по validation mIoU.
- mIoU лучшей модели на валидации: **{metrics['best_val_miou']:.4f}**.
- Время обучения и итоговой оценки: {metrics['training_seconds'] / 60:.1f} мин.

Тестовые изображения не используются для обновления весов и выбора эпохи.
Показатели ниже рассчитаны на тесте после загрузки лучшей модели.

| Метрика на тесте | Значение |
| --- | --- |
| mIoU | **{metrics['miou']:.4f}** |
| Macro Dice | **{metrics['macro_dice']:.4f}** |
| Pixel accuracy | **{metrics['pixel_accuracy']:.2%}** |
| Weighted cross-entropy | {metrics['loss']:.4f} |

IoU = TP / (TP + FP + FN), Dice = 2TP / (2TP + FP + FN).
Матрица ошибок суммируется по всем размеченным пикселям теста;
macro-метрики усредняются по классам. Полностью отсутствующие классы
исключаются из среднего, а не получают искусственно идеальную оценку.

| Класс | IoU | Dice | Истинных пикселей |
| --- | --- | --- | --- |
{chr(10).join(rows)}

## Визуализация

![Обучение](outputs/learning_curves.png)

![IoU классов](outputs/class_iou.png)

![Примеры сегментации](outputs/predictions.png)

На примерах: изображение, истинная маска, ответ U-Net и наложение маски.
Шесть тестовых кадров выбраны случайно с seed 42, без отбора по качеству.
Цвета соответствуют легенде; черные поля не участвуют в оценке.

## Ограничения и вывод

Разработан полный цикл локальной подготовки, обучения, сохранения и применения
модели семантической сегментации. Результаты получены на реальном VDD;
искусственные данные используются только в автоматических проверках.

Это учебная модель на уменьшенном разрешении. Маленькие объекты и тонкие границы
теряют детали при масштабировании. Pixel accuracy зависит от преобладающих
классов, поэтому качество следует оценивать вместе с mIoU и таблицей классов.
Лучший IoU: «{strongest['name']}» ({strongest['iou']:.4f});
худший: «{weakest['name']}» ({weakest['iou']:.4f}). Нулевой IoU означает, что
правильное выделение этого класса в данном эксперименте не достигнуто.
Один запуск на исходном разбиении не характеризует устойчивость к новым сценам,
погоде и камерам. Семантическая маска сама по себе не гарантирует безопасного
управления или посадки дрона.

Воспроизведение и команды запуска приведены в [README.md](README.md).
Исходный датасет и его обработанные версии не следует распространять вместе
с лабораторной; условия использования указаны авторами VDD.
'''
    args.report.write_text(report, encoding='utf-8')
    print(args.report.resolve())


if __name__ == '__main__':
    main()
