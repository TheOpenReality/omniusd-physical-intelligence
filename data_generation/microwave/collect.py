"""Coordinate source practice, freeze the notes and rescore new simulations."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from evaluation.microwave.sim.protocol import ARCHIVE, assigned, memory, schedule
from evaluation.microwave.grader import grade
from evaluation.microwave.verify_autonomous import grading


def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2)
        f.write('\n')


def init(root, recorded):
    root.mkdir(parents=True)
    (root / 'memory').mkdir()
    save(root / 'plan.json', schedule())
    if recorded:
        for src in (ARCHIVE / 'memory').glob('*.txt'):
            if src.name in ('JustRUA.txt', 'Open-RUA.txt'):
                shutil.copyfile(src, root / 'memory' / src.name)
        freeze(root, recorded=True)


def feedback(root, channel):
    job, _, _ = assigned(root, channel)
    if job['phase'] != 'practice':
        raise ValueError('Only practice returns feedback to the operator')
    score = json.loads((root / job['id'] / 'score.json').read_text())
    return {k: score[k] for k in ('success', 'events_s', 'failures')}


def practice_source(root):
    settings, rows = check_trials(root, schedule()['practice'])
    return dict(notes='fresh', settings=settings, practice=rows)


def freeze(root, recorded=False):
    source = {'notes': 'archived'} if recorded else practice_source(root)
    hashes = []
    for framework in ('JustRUA', 'Open-RUA'):
        name = f'memory/{framework}.txt'
        content = (root / name).read_bytes()
        if not 0 < len(content.decode('utf-8').split()) <= 450:
            raise ValueError(f'Expected a nonempty note up to 450 words for {framework}')
        hashes.append(hashlib.sha256(content).hexdigest() + '  ' + name)
    with (root / 'MEMORY.sha256').open('x') as f:
        f.write('\n'.join(hashes) + '\n')
    save(root / 'source.json', source)


def check_trials(root, jobs, settings=None):
    rows, resets = [], {}
    for job in jobs:
        _, xy, channel = assigned(root, job['channel'])
        d = root / job['id']
        manifest = json.loads((d / 'run.json').read_text())
        practice = job['phase'] == 'practice'
        # Rechecking practice after the freeze must never inject either memo.
        note = '' if practice else memory(root, job)
        expected = hashlib.sha256(note.encode()).hexdigest() if note else None
        if (manifest['trial'] != job or manifest['autonomous_sha256'] != expected
                or manifest['reference_hashes'] or manifest['features_hash']):
            raise ValueError(f'Wrong assignment or memory in {d}')
        config = grading(job['model'])
        if manifest['grading'] != config or manifest['layout']['food_xy_m'] != xy:
            raise ValueError(f'Unexpected placement or scoring parameters in {d}')
        limits = manifest['control_limits']
        shared = {k: manifest[k] for k in ('model', 'reasoning', 'transport', 'camera_config')}
        shared.update({k: limits[k] for k in ('physics_hz', 'action_hz', 'decisions', 'max_actions', 'after_stop_s')})
        shared.update({k: manifest['asset_versions'][k] for k in ('robot', 'food')})
        if shared['model'] == 'recorded-actions' or (settings is not None and shared != settings):
            raise ValueError(f'Recorded controls or inconsistent experiment settings in {d}')
        settings = shared
        with (d / 'trace.jsonl').open() as f:
            ticks = list(map(json.loads, f))
        score = grade(ticks, **config)
        if score != json.loads((d / 'score.json').read_text()):
            raise ValueError(f'Score mismatch in {d}')
        if practice and feedback(root, channel) != json.loads((root / 'memory' / f'{channel}.json').read_text()):
            raise ValueError(f'Feedback changed at {channel}')
        sensors = json.loads((d / 'observations/000/sensors.json').read_text())
        scene = hashlib.sha256((d / 'scene.usda').read_bytes()).hexdigest()
        evidence = [manifest[k] for k in ('layout', 'asset_versions', 'grading', 'control_limits', 'camera_config')]
        evidence.extend([ticks[0], sensors, scene, settings, manifest['source_sha256']])
        digest = hashlib.sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest()
        slot = job['model'], job['placement']
        if resets.setdefault(slot, digest) != digest:
            raise ValueError(f'Unmatched physical reset or configuration in {d}')
        rows.append(dict(id=job['id'], layout_sha256=digest, success=score['success']))
    return settings, rows


def results(root):
    if (root / 'replay.json').exists():
        raise ValueError('Recorded controls cannot be submitted as a new evaluation')
    source = json.loads((root / 'source.json').read_text())
    if source['notes'] == 'archived':
        for name in ('JustRUA.txt', 'Open-RUA.txt'):
            if (root / 'memory' / name).read_bytes() != (ARCHIVE / 'memory' / name).read_bytes():
                raise ValueError(f'Changed archived note: {name}')
    elif source != practice_source(root):
        raise ValueError('Practice settings or evidence changed after the freeze')
    _, rows = check_trials(root, schedule()['jobs'], source.get('settings'))
    with (root / 'results.jsonl').open('x') as f:
        for row in rows:
            print(json.dumps(row), file=f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    verbs = parser.add_subparsers(dest='command', required=True)
    for verb in ('init','feedback','freeze','results'):
        sub = verbs.add_parser(verb)
        sub.add_argument('run', type=Path)
        if verb == 'init':
            sub.add_argument('--recorded', action='store_true', help='Use the two published notes and skip practice')
        elif verb == 'feedback':
            sub.add_argument('channel')
    args = parser.parse_args()
    root = args.run.resolve()
    if args.command == 'init':
        init(root, args.recorded)
    elif args.command == 'feedback':
        reply = feedback(root, args.channel)
        save(root / 'memory' / f'{args.channel}.json', reply)
        print(json.dumps(reply))
    elif args.command == 'freeze':
        freeze(root)
    else:
        results(root)
