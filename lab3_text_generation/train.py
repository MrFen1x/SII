import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset
from model import CharGRU, generate


def windows(tokens, length=64):
    count = (len(tokens) - 1) // length
    if count < 1:
        raise ValueError('Text split is too short')
    return TensorDataset(tokens[:count * length].reshape(count, length),
                         tokens[1:count * length + 1].reshape(count, length))


def evaluate(model, loader):
    model.eval()
    total, count = 0.0, 0
    with torch.inference_mode():
        for x, y in loader:
            logits, _ = model(x)
            total += torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction='sum').item()
            count += y.numel()
    return total / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--data', type=Path, default=Path('data/input.txt'))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    text = args.data.read_text(encoding='utf-8')
    a, b = int(len(text) * .8), int(len(text) * .9)
    chars = ['<UNK>'] + sorted(set(text[:a]))
    mapping = {char: i for i, char in enumerate(chars)}
    splits = [text[:a], text[a:b], text[b:]]
    datasets = [windows(torch.tensor([mapping.get(c, 0) for c in part])) for part in splits]
    loaders = [DataLoader(d, batch_size=64, shuffle=i == 0,
                          generator=torch.Generator().manual_seed(42)) for i, d in enumerate(datasets)]
    model = CharGRU(len(chars))
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    output = Path('outputs')
    output.mkdir(exist_ok=True)
    history, best = [], float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for x, y in loaders[0]:
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            total += loss.item() * y.numel()
            count += y.numel()
        validation = evaluate(model, loaders[1])
        history.append(dict(epoch=epoch, train_loss=total/count, val_loss=validation))
        print(f'Epoch {epoch}: train={total/count:.4f}, val={validation:.4f}', flush=True)
        if validation < best:
            best = validation
            torch.save(dict(model_state=model.state_dict(), chars=chars, hidden=128, epoch=epoch), output/'best_model.pt')
    checkpoint = torch.load(output/'best_model.pt', weights_only=True)
    model.load_state_dict(checkpoint['model_state'])
    test = evaluate(model, loaders[2])
    metrics = dict(test_loss=test, perplexity=math.exp(test), best_val_loss=best,
                   best_epoch=checkpoint['epoch'], epochs=args.epochs, vocabulary=len(chars),
                   corpus_characters=len(text), split_characters=[len(s) for s in splits],
                   evaluated_tokens=[len(d)*64 for d in datasets],
                   sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(), seed=42,
                   batch_size=64, sequence_length=64, lr=.002)
    (output/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    (output/'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
    # UNK is not a real character; suppress it for text generation.
    with torch.no_grad():
        model.head.bias[0] = -1e9
    samples = '\n\n'.join(f'Temperature={t}\n'+generate(model, chars, temperature=t) for t in [.5,.8,1.0])
    (output/'samples.txt').write_text(samples, encoding='utf-8')
    fig, ax = plt.subplots(figsize=(8,4))
    for key in ['train_loss','val_loss']:
        ax.plot([r['epoch'] for r in history], [r[key] for r in history], label=key)
    ax.set(xlabel='Epoch', ylabel='Cross-entropy')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output/'learning_curves.png', dpi=160)
    plt.close(fig)
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
