"""Dataset-level segmentation metrics; void/padded pixels are excluded."""
import numpy as np
import torch
from dataset import CLASSES, IGNORE


def update_confusion(matrix, prediction, target):
    valid = target != IGNORE
    index = target[valid] * len(CLASSES) + prediction[valid]
    matrix += torch.bincount(index, minlength=len(CLASSES)**2).reshape(7, 7)


def summarize(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    tp = matrix.diagonal()
    actual, predicted = matrix.sum(1), matrix.sum(0)
    union, denominator = actual + predicted - tp, actual + predicted
    iou = np.divide(tp, union, out=np.full(7, np.nan), where=union > 0)
    dice = np.divide(2 * tp, denominator, out=np.full(7, np.nan), where=denominator > 0)
    return dict(pixel_accuracy=float(tp.sum() / max(matrix.sum(), 1)),
                miou=float(np.nanmean(iou)), macro_dice=float(np.nanmean(dice)),
                per_class=[dict(name=name, iou=None if np.isnan(iou[i]) else float(iou[i]),
                                dice=None if np.isnan(dice[i]) else float(dice[i]),
                                support=int(actual[i])) for i, name in enumerate(CLASSES)])
