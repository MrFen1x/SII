from pathlib import Path
import urllib.request

URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'

if __name__ == '__main__':
    path = Path('data/input.txt')
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            text = response.read().decode('utf-8')
        if len(text) < 10000:
            raise ValueError('Unexpected corpus size')
        path.write_text(text, encoding='utf-8')
    print(path.resolve())
