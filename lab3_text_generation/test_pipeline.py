import unittest
import torch
from model import CharGRU, generate
from train import windows


class PipelineTests(unittest.TestCase):
    def test_next_character_alignment(self):
        dataset = windows(torch.arange(21), length=4)
        self.assertEqual(len(dataset), 5)
        for x, y in dataset:
            self.assertTrue(torch.equal(x + 1, y))

    def test_model_gradients_and_state(self):
        model = CharGRU(4, hidden=8)
        logits, state = model(torch.tensor([[0, 1, 2]]))
        self.assertEqual(logits.shape, (1, 3, 4))
        self.assertEqual(state.shape, (1, 1, 8))
        logits.sum().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_generation_repeatable_and_validated(self):
        model = CharGRU(3, hidden=8)
        first = generate(model, ['a','b','c'], prompt='a', length=10)
        self.assertEqual(len(first), 11)
        self.assertEqual(first, generate(model, ['a','b','c'], prompt='a', length=10))
        with self.assertRaises(ValueError):
            generate(model, ['a','b','c'], prompt='x')
        with self.assertRaises(ValueError):
            generate(model, ['a','b','c'], prompt='a', temperature=0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
