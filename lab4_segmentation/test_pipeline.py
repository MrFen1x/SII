"""Tests use temporary artificial data, not VDD examples or network access."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dataset import VDDDataset
from metrics import summarize, update_confusion
from model import UNet
from prepare_data import letterbox
from train import epoch


class PipelineTests(unittest.TestCase):
    def test_model_shape_and_gradients(self):
        model = UNet(base=4)
        x = torch.rand(2, 3, 33, 41)
        y = torch.randint(0, 7, (2, 33, 41))
        logits = model(x)
        self.assertEqual(logits.shape, (2, 7, 33, 41))
        torch.nn.functional.cross_entropy(logits, y).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_metrics_ignore_void_and_count_errors(self):
        target = torch.tensor([[0, 0, 1, 255]])
        prediction = torch.tensor([[0, 1, 1, 6]])
        matrix = torch.zeros(7, 7, dtype=torch.long)
        update_confusion(matrix, prediction, target)
        self.assertEqual(matrix.sum().item(), 3)
        scores = summarize(matrix.numpy())
        self.assertAlmostEqual(scores['pixel_accuracy'], 2 / 3)
        self.assertAlmostEqual(scores['miou'], 0.5)
        self.assertAlmostEqual(scores['macro_dice'], 2 / 3)
        self.assertIsNone(scores['per_class'][6]['iou'])

    def test_resize_preserves_label_ids_and_ignores_padding(self):
        mask = Image.fromarray(np.array([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=np.uint8))
        result, box = letterbox(mask, 32, is_mask=True)
        self.assertEqual(box, (0, 8, 32, 16))
        self.assertEqual(set(np.unique(result)), {1, 2, 3, 4, 255})
        self.assertTrue((np.asarray(result)[:8] == 255).all())

    def test_paired_augmentation_alignment_and_validation_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = np.tile(np.repeat(np.arange(4, dtype=np.uint8), 8), (32, 1))
            # Only class 3 has a visible image feature; flips/rotations must align it.
            rgb = np.repeat(((target == 3) * 255).astype(np.uint8)[..., None], 3, axis=2)
            Image.fromarray(rgb).save(root / 'image.png')
            Image.fromarray(target).save(root / 'mask.png')
            (root / 'manifest.json').write_text(json.dumps(dict(records=[
                dict(split='train', image='image.png', mask='mask.png'),
                dict(split='val', image='image.png', mask='mask.png')
            ])))
            original = VDDDataset(root, 'val')[0]
            dataset = VDDDataset(root, 'train', augment=True)
            for _ in range(10):
                x, y = dataset[0]
                self.assertTrue(torch.equal(x[0] > 0.5, y == 3))
                self.assertEqual(set(y.unique().tolist()), {0, 1, 2, 3})
            self.assertTrue(torch.equal(original[0], VDDDataset(root, 'val')[0][0]))
            with self.assertRaises(ValueError):
                VDDDataset(root, 'val', augment=True)

    def test_evaluation_does_not_update_parameters(self):
        model = UNet(base=4)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        loader = [(torch.rand(2, 3, 32, 32), torch.zeros(2, 32, 32, dtype=torch.long))]
        scores, matrix = epoch(model, loader, torch.device('cpu'), torch.ones(7))
        self.assertTrue(np.isfinite(scores['loss']))
        self.assertEqual(matrix.sum(), 2048)
        self.assertTrue(all(torch.equal(before[key], value) for key, value in model.state_dict().items()))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
