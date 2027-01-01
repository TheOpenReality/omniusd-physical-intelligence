"""Check the Figure 8 pairs and images, or summarize 36 fresh physical verdicts."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from data_generation.microwave.plan import schedule
from evaluation.microwave.verify_autonomous import report

ROOT = REPO / 'results/microwave'


def rows(name):
    with (ROOT / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def figure(images, replays):
    plan = schedule()
    if plan != json.loads((ROOT / 'autonomous/plan.json').read_text()):
        raise ValueError('The planner no longer generates the frozen assignments')
    report(ROOT / 'autonomous')
    trials = {t['channel']: t for t in rows('autonomous/trials.csv')}
    remaining = {j['channel'] for j in plan['jobs']}
    for pair in rows('pairs.csv'):
        for prefix, condition in [('direct','direct'), ('with_notes','rehearsal')]:
            channel = pair[prefix + '_id']
            t = trials[channel]
            if (channel not in remaining or t['framework'] != pair['framework'] or
                t['model'] != pair['microwave'] or t['placement'] != pair['placement'] or
                t['condition'] != condition or t['success'] != pair[prefix + '_success']):
                raise ValueError(f'Figure 8 pair mismatch at {channel}')
            remaining.remove(channel)
    if remaining:
        raise ValueError(f'Unpaired Figure 8 trials: {remaining}')

    frame_rows = rows('frames.csv')
    hashes = {name: h for h, name in (line.split('  ') for line in (ROOT/'images.sha256').read_text().splitlines())}
    if len(frame_rows) != 9 or {f['file'] for f in frame_rows} != set(hashes):
        raise ValueError('Figure 8 image index mismatch')
    for f in frame_rows:
        t = trials[f['trial']]
        if (t['framework'] != 'Open-RUA' or t['placement'] != '2' or
                t['condition'] not in ('practice','rehearsal') or f['replay'] != t['id'] + '/replay.mp4' or
                int(f['fps']) != 24 or not 0 <= int(f['frame_0based']) < (int(t['samples'])+4)//5):
            raise ValueError(f"Invalid source for {f['file']}")
        if images and hashlib.sha256((images/f['file']).read_bytes()).hexdigest() != hashes[f['file']]:
            raise ValueError(f"Wrong image bytes for {f['file']}")
        if replays and hashlib.sha256((replays/f['replay']).read_bytes()).hexdigest() != f['replay_sha256']:
            raise ValueError(f"Wrong source video for {f['file']}")
    print('Figure 8: 18 matched pairs and nine frame records agree with the experiment.')
    if images:
        print('All nine supplied image files match the report hashes.')
    if replays:
        print('All indexed frames refer to verified replay files.')


def summarize(path):
    planned = {t['id']: t for t in schedule()['jobs']}
    layouts, scores = {}, Counter()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        trial = planned.pop(row['id'])
        key = trial['model'], trial['placement']
        digest = row['layout_sha256']
        if (type(row['success']) is not bool or len(bytes.fromhex(digest)) != 32
                or layouts.setdefault(key, digest) != digest):
            raise ValueError(f"Invalid verdict or unmatched reset for {trial['id']}")
        scores[trial['framework'], trial['condition'], trial['model']] += row['success']
    if planned or len(set(layouts.values())) != 9:
        raise ValueError('Expected 36 complete verdicts for nine distinct model/placement configurations')
    for name in ('JustRUA', 'Open-RUA'):
        for condition in ('direct', 'rehearsal'):
            values = [scores[name, condition, m] for m in ('M1','M2','M3')]
            print(f'{name:9} {condition:10} {sum(values)}/9',
                  *(f'M{i}={n}/3' for i,n in enumerate(values, 1)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--new-run', type=Path, help='results.jsonl from the new-run collector')
    parser.add_argument('--images', type=Path, help='Optional directory with the nine report images')
    parser.add_argument('--replays', type=Path, help='Optional root of the original source video archive')
    args = parser.parse_args()
    if args.new_run:
        if args.images or args.replays:
            parser.error('Frame checks apply only to the archived experiment')
        summarize(args.new_run)
    else:
        figure(args.images, args.replays)
