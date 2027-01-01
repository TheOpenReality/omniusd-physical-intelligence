"""Resolve and check local USD layers for all four appliances and the E01 payload."""
import argparse
import hashlib
import json
import os
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / 'configs/microwave.json'


def resolve():
    config = json.loads(CONFIG.read_text())
    roots = {key: Path(os.environ[key]).resolve() for key in config['sha256']}
    for key, files in config['sha256'].items():
        for relative, expected in files.items():
            path = roots[key] / relative
            with path.open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                    raise ValueError(f'Asset version mismatch at {path}')
        print(f'{key}: {len(files)} files verified')
    return {k: str(roots['NVIDIA_ASSETS' if k == 'food' else 'USDROOT'] / v)
            for k, v in config['entry_points'].items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Write the absolute entry points to a new local file')
    args = parser.parse_args()
    paths = resolve()
    if args.out:
        with args.out.open('x') as f:
            json.dump(paths, f, indent=2)
            f.write('\n')
