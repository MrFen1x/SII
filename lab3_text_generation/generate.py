import argparse
from pathlib import Path
import torch
from model import CharGRU, generate

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prompt', default='ROMEO:')
    parser.add_argument('--length', type=int, default=500)
    parser.add_argument('--temperature', type=float, default=.8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load('outputs/best_model.pt', map_location='cpu', weights_only=True)
    model = CharGRU(len(checkpoint['chars']), checkpoint['hidden'])
    model.load_state_dict(checkpoint['model_state'])
    with torch.no_grad():
        model.head.bias[0] = -1e9
    text = generate(model, checkpoint['chars'], args.prompt, args.length, args.temperature)
    Path('outputs/generated.txt').write_text(text, encoding='utf-8')
    print(text)
