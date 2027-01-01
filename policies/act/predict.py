"""Read one X5 observation and predict an action chunk from a historical ACT weight."""
import argparse
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True, help='Policy archive containing outputs/act_ycb')
    parser.add_argument('--seed', type=int, choices=(8121, 8123, 8125), required=True)
    parser.add_argument('--arm', choices=('repeat', 'omni100'), required=True)
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    os.environ['AO'] = str(args.archive / 'outputs/act_ycb')
    import numpy as np
    from model_act import Transform, load, sha
    with (ROOT / 'results/act/selected.csv').open() as f:
        row, = [r for r in csv.DictReader(f) if int(r['initial_seed']) == args.seed
                and (r['condition'] == '100') == (args.arm == 'omni100')]
    path = args.archive / row['path']
    if sha(path) != row['sha256'] or sha(args.archive / row['stats']) != row['stats_sha256']:
        raise ValueError('Historical weights or normalization data do not match the selected pair')
    net, meta = load(path, args.device)
    with np.load(args.observation, allow_pickle=False) as obs:
        actions = Transform(args.device).predict(net, obs['state'][None], obs['rgb'][None])
    with args.out.open('xb') as dst:
        np.save(dst, actions[0], allow_pickle=False)
    print(f"Loaded step {meta['step']}, wrote {actions[0].shape} actions.")


if __name__ == '__main__':
    main()
