"""Replay a recorded X5 command sequence in Isaac Sim without an inference service."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'sim'))
from backend.turn import exchange
from protocol import ARCHIVE, assigned
from data_generation.microwave.collect import init, save
from data_generation.microwave.prepare_assets import resolve


def replay(root, channel):
    # Keep deterministic interface checks separate from fresh policy sessions.
    if not root.exists():
        paths = resolve()
        init(root, recorded=True)
        save(root / 'assets.json', paths)
        save(root / 'replay.json', {'mode': 'recorded controls only'})
    if not (root / 'replay.json').is_file():
        raise ValueError('Use a new replay directory, separate from live evaluations')
    job, _, _ = assigned(root, channel)
    if (root / job['id']).exists() or (root / 'channels' / channel).exists():
        raise FileExistsError(f'{channel} has already started in {root}')
    actions = (ARCHIVE / 'actions' / f'{channel}.jsonl').read_text().splitlines()
    env = dict(os.environ, RUA_WORK=str(root), RUA_MODEL='recorded-actions', RUA_EFFORT='none',
               RUA_ASSET_CONFIG=str(root / 'assets.json'))
    actor = subprocess.Popen(['bash', str(HERE / 'run.sh'), channel], env=env)
    inbox = root / 'channels' / channel / 'inbox'
    for i, line in enumerate(actions, 1):
        while not (inbox / f'{i:03d}' / 'request.json').exists():
            if actor.poll() is not None or (inbox / 'closed.json').exists():
                raise RuntimeError(f'Simulator exited before decision {i}. See {root}/logs/{channel}.log')
            time.sleep(.1)
        exchange(inbox, i, json.loads(line), 0, False)
    if actor.wait():
        raise RuntimeError(f'Simulation failed. See {root}/logs/{channel}.log')
    measured = json.loads((root / job['id'] / 'score.json').read_text())
    expected = json.loads((ARCHIVE / 'scores' / f'{channel}.json').read_text())
    print(f"{channel}: {len(actions)} recorded actions, success={measured['success']}, "
          f"full verdict identical={measured == expected}, failures={measured['failures']}")
    if measured['success'] != expected['success']:
        raise SystemExit('Task outcome differs from the archived run')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('channel', choices=('A02', 'A05'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    replay(args.out.resolve(), args.channel)
