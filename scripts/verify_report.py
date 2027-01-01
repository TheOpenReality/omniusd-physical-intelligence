#!/usr/bin/env python3
"""Audit the numerical evidence for Figures 7 and 8 without running a robot."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / 'results' / name).open() as f:
        return list(csv.DictReader(f))


def run(*args):
    subprocess.run([sys.executable, '-B', *args], cwd=ROOT, check=True)


def check_act(folder):
    weights = read('act/selected.csv')
    keys = {(int(r['initial_seed']), int(r['step']), int(r['condition'])) for r in weights}
    if len(weights) != 6 or keys != {(s, t, c) for s, t in [(8121, 18000), (8123, 18000), (8125, 16000)]
                                   for c in [0, 100]}:
        raise ValueError('Incorrect ACT checkpoint selection')
    if folder:
        for row in weights:
            for name in ('path', 'stats'):
                expected = row['sha256' if name == 'path' else 'stats_sha256']
                path = folder / row[name]
                with path.open('rb') as src:
                    if hashlib.file_digest(src, 'sha256').hexdigest() != expected:
                        raise ValueError(f'Mismatch in {path}')
            with (folder / row['path']).open('rb') as stream:
                size = int.from_bytes(stream.read(8), 'little')
                header = json.loads(stream.read(size))
            meta = json.loads(header['__metadata__']['protocol'])
            arm = 'omni100' if row['condition'] == '100' else 'repeat'
            if (meta['arm'], meta['seed'], meta['step'], meta['stats']) != (
                    arm, int(row['target_stage_seed']), int(row['step']), row['stats_sha256']):
                raise ValueError(f"Metadata mismatch in {row['path']}")
        print('Verified 6 development-selected weights, branch metadata and normalization data.')
    print('Figure 7(b) · ACT. Reported counts only, selected at 18k / 18k / 16k.')
    reported = read('act/reported.csv')
    if len(reported) != 4 or {(r['split'], r['condition']): (int(r['successes']), int(r['trials'])) for r in reported} != {
            ('unseen', 'ycb_first'): (2, 240), ('unseen', 'omni_first'): (23, 240),
            ('familiar_new_pose', 'ycb_first'): (12, 93), ('familiar_new_pose', 'omni_first'): (21, 93)}:
        raise ValueError('Historical ACT report totals changed')
    for row in reported:
        wins, n = int(row['successes']), int(row['trials'])
        print(f"  {row['split']} {row['condition']}: {wins}/{n} ({wins/n:.2%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orders', action='store_true', help='Also rebuild the π0.5 schedules with NumPy')
    parser.add_argument('--act-archive', type=Path, help='Root of an authorized archive containing outputs/act_ycb')
    parser.add_argument('--iw-archive', type=Path, help='Original IW-full-final.zip for a nested score check')
    parser.add_argument('--images', type=Path, help='Original microwave PNG folder for optional checksum verification')
    args = parser.parse_args()
    print('Historical score tables. The ACT tables in this group use a fixed 20k checkpoint.', flush=True)
    run('scripts/verify_policy_results.py')
    if args.orders:
        run('scripts/rebuild_pi05_orders.py')
    runs = json.loads((ROOT / 'results/recipes/orders.json').read_text())['runs']
    hashes = {r['run']: r['sha256'] for r in read('recipes/adapters.csv') if r['run'] != 'common'}
    if hashes != {k: v['checkpoint_sha256'] for k,v in runs.items()}:
        raise ValueError('Mismatch between adapter index and experiment recipes')
    rows = read('paired/dojo.csv')
    print('\nFigure 7(a) · π0.5. Same layouts across three training seeds.')
    for name in ('official', 'scale1400', 'mixed5340', 'scale10k'):
        wins = sum(int(row[name]) for row in rows)
        print(f'  {name}: {wins}/{len(rows)} ({wins/len(rows):.2%})')
    check_act(args.act_archive)
    print('  Independent ACT retest. New supplemental poses and estimated controller limits.', flush=True)
    run('evaluation/ycb/retest.py')
    print('\nFigure 7(c) · InternW0-Delta. Recompute matched simulation counts.', flush=True)
    run('policies/internw0_delta/run.py', 'verify')
    archive = ['--archive', args.iw_archive.resolve()] if args.iw_archive else []
    run('evaluation/robodojo/internw0_delta/score.py', 'verify', *archive)
    run('evaluation/robodojo/internw0_delta/evaluate.py', 'verify', *(archive if args.orders else []))
    run('scripts/verify_iw_recovery.py')
    print('\nFigure 8 · Autonomous microwave rehearsal. Rescore the physics and check report pairs.', flush=True)
    images = ['--images', args.images.resolve()] if args.images else []
    run('evaluation/microwave/score.py', *images)


if __name__ == '__main__':
    main()
