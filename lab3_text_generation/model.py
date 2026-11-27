import torch
from torch import nn


class CharGRU(nn.Module):
    def __init__(self, vocabulary, hidden=128):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, 64)
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocabulary)

    def forward(self, x, state=None):
        output, state = self.gru(self.embedding(x), state)
        return self.head(output), state


@torch.inference_mode()
def generate(model, chars, prompt='ROMEO:', length=500, temperature=0.8, seed=42):
    if not prompt or temperature <= 0 or length < 0:
        raise ValueError('Invalid generation parameters')
    mapping = {char: i for i, char in enumerate(chars)}
    if any(char not in mapping for char in prompt):
        raise ValueError('Prompt contains characters outside the vocabulary')
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    logits, state = model(torch.tensor([[mapping[char] for char in prompt]]))
    result = prompt
    for _ in range(length):
        probability = (logits[0, -1] / temperature).softmax(0)
        token = torch.multinomial(probability, 1, generator=generator)
        result += chars[token.item()]
        logits, state = model(token.reshape(1, 1), state)
    return result
