"""Boundary checks for local data loading and model inference; no network access."""
import gzip
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from data import load_dataset
from model import FashionCNN
from augmentation import FashionAugment
from train import run_epoch
from torch.utils.data import DataLoader, TensorDataset


class PipelineTests(unittest.TestCase):
    def test_augmentation_preserves_input_and_is_reproducible(self):
        images = torch.rand(8, 1, 28, 28)
        original = images.clone()
        first = FashionAugment(42)
        result = first(images)
        self.assertTrue(torch.equal(images, original))
        self.assertEqual(result.shape, images.shape)
        self.assertTrue(torch.isfinite(result).all())
        self.assertGreaterEqual(result.min().item(), 0)
        self.assertLessEqual(result.max().item(), 1)
        self.assertTrue(torch.equal(result, FashionAugment(42)(images)))
        self.assertFalse(torch.equal(result, first(images)))

    def test_evaluation_never_applies_augmentation(self):
        loader = DataLoader(TensorDataset(torch.rand(2, 1, 28, 28), torch.tensor([0, 1])))
        forbidden = unittest.mock.Mock(side_effect=AssertionError('Evaluation augmented'))
        run_epoch(FashionCNN(), loader, torch.device('cpu'), augmentation=forbidden)
        forbidden.assert_not_called()

    def write_idx(self, root, labels=(0, 9), truncate=False):
        pixels = np.arange(len(labels) * 784, dtype=np.int32).astype(np.uint8)
        with gzip.open(root / 'train-images-idx3-ubyte.gz', 'wb') as stream:
            stream.write(struct.pack('>IIII', 2051, len(labels), 28, 28))
            stream.write(pixels.tobytes()[:-1] if truncate else pixels.tobytes())
        with gzip.open(root / 'train-labels-idx1-ubyte.gz', 'wb') as stream:
            stream.write(struct.pack('>II', 2049, len(labels)))
            stream.write(bytes(labels))

    def test_local_loading_preserves_labels_shape_and_pixel_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_idx(root)
            with patch('urllib.request.urlopen', side_effect=AssertionError('Network forbidden')):
                dataset = load_dataset(root)
            images, labels = dataset.tensors
            self.assertEqual(tuple(images.shape), (2, 1, 28, 28))
            self.assertEqual(labels.tolist(), [0, 9])
            self.assertEqual(labels.dtype, torch.int64)
            self.assertEqual(images.min().item(), 0)
            self.assertEqual(images.max().item(), 1)
            self.assertAlmostEqual(images[0, 0, 0, 1].item(), 1 / 255)

    def test_missing_files_fail_without_downloading(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('urllib.request.urlopen', side_effect=AssertionError('Network forbidden')):
                with self.assertRaises(FileNotFoundError):
                    load_dataset(directory)

    def test_corrupt_pixels_and_invalid_labels_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_idx(root, truncate=True)
            with self.assertRaises(ValueError):
                load_dataset(root)
            self.write_idx(root, labels=(0, 10))
            with self.assertRaises(ValueError):
                load_dataset(root)

    def test_model_outputs_finite_logits_and_supports_training(self):
        model = FashionCNN()
        output = model(torch.rand(2, 1, 28, 28))
        self.assertEqual(tuple(output.shape), (2, 10))
        loss = torch.nn.functional.cross_entropy(output, torch.tensor([0, 9]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
