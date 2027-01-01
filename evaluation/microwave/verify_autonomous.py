"""Rescore the frozen autonomous microwave experiment from its public physics ticks."""
import argparse
import csv
from hashlib import sha256
import json
import lzma
from pathlib import Path

if __package__:
    from . import grader
else:
    import grader

ROOT = Path(__file__).resolve().parents[2] / 'results/microwave/autonomous'
PLAN_SHA256 = '7feda5c34698e45f2c77ed233a89b47d2534918164904932dacb30d6ae5e7b33'
GRADER_SHA256 = '152cb30f4029aea81845efd57649bf9bdd9493eddb33728d5276cdf710e2e863'
TRIALS_SHA256 = 'f701c40b607ebf86770e9c088c47478257e89d6b1347dfdf35f1167df883473f'
IDENTITY = ('channel', 'id', 'framework', 'phase', 'model', 'placement', 'condition')
FLAGS = (*grader.FLAGS, 'housing_contact')
FIELDS = ('t', 'food_x_m', 'food_y_m', 'food_z_m', 'center_x_m', 'center_y_m', 'center_z_m',
          'speed_m_s', 'door_fraction', *FLAGS)


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'SHA-256 mismatch in {path}')
    return data


def grading(model):
    return dict(start_mode='timer' if model == 'M2' else 'button',
                height_min_m=0.012, height_max_m=0.045, max_speed_m_s=0.08)


def ticks(data):
    # Each CSV record is one signal. Transpose without truncating a short signal.
    columns = []
    for key, (label, *values) in zip(FIELDS, csv.reader(data.decode('ascii').splitlines()), strict=True):
        if label != key:
            raise ValueError(f'Expected {key}, found {label}')
        columns.append(map(bool, map(int, values)) if key in FLAGS else map(float, values))
    for sample in zip(*columns, strict=True):
        yield dict(t=sample[0], food_xyz_m=list(sample[1:4]), center_xyz_m=list(sample[4:7]),
                   speed_m_s=sample[7], door_fraction=sample[8], **dict(zip(FLAGS, sample[9:])))


def verify(root=ROOT):
    checked(Path(grader.__file__), GRADER_SHA256)
    plan = json.loads(checked(root / 'plan.json', PLAN_SHA256))
    jobs = plan['practice'] + plan['jobs']
    memory = root / 'memory'
    memos = {name: sha256((memory / f'{name}.txt').read_bytes()).hexdigest()
             for name in ('JustRUA', 'Open-RUA')}
    index = checked(root / 'trials.csv', TRIALS_SHA256)
    trials = csv.DictReader(index.decode().splitlines())
    resets, scores = {}, {}
    for job, trial in zip(jobs, trials, strict=True):
        channel, model = job['channel'], job['model']
        memo = memos[job['framework']] if job['condition'] == 'rehearsal' else ''
        if any(str(job[k]) != trial[k] for k in IDENTITY) or trial['memory_sha256'] != memo:
            raise ValueError(f'Schedule or memo mismatch in {channel}')

        data = lzma.decompress((root / 'traces' / f'{channel}.csv.xz').read_bytes())
        if sha256(data).hexdigest() != trial['csv_sha256']:
            raise ValueError(f'Changed scoring signals in {channel}')
        rows = list(ticks(data))
        slot = model, job['placement']
        state = trial['reset_sha256'], rows[0]
        if resets.setdefault(slot, state) != state:
            raise ValueError(f'Unmatched initial state in {channel}')

        score = grader.grade(rows, **grading(model))
        original = checked(root / 'scores' / f'{channel}.json', trial['score_sha256'])
        if (score != json.loads(original) or int(trial['success']) != score['success']
                or trial['failures'].split() != score['failures']
                or not int(trial['samples']) == len(rows) == 1 + 4 * int(trial['controls']) + 60):
            raise ValueError(f'Grade or tick count mismatch in {channel}')
        if job['phase'] == 'practice':
            feedback = checked(memory / f'{channel}.json', trial['feedback_sha256'])
            if json.loads(feedback) != {k: score[k] for k in ('success', 'events_s', 'failures')}:
                raise ValueError(f'Practice feedback mismatch in {channel}')
        scores[channel] = score
    if len({state[0] for state in resets.values()}) != 12:
        raise ValueError('Expected distinct resets for nine test and three practice placements')
    return scores


def report(root):
    scores = verify(root)
    plan = json.loads((root / 'plan.json').read_bytes())
    samples = sum(s['samples'] for s in scores.values())
    print(f'Autonomous microwave · 6 practices and 36 tests rescored from {samples:,} physics ticks.')
    for name in ('JustRUA', 'Open-RUA'):
        practice = sum(scores[j['channel']]['success'] for j in plan['practice'] if j['framework'] == name)
        tests = {(j['model'], j['placement'], j['condition']): scores[j['channel']]['success']
                 for j in plan['jobs'] if j['framework'] == name}
        models = ('M1', 'M2', 'M3')
        pairs = [(tests[m, p, 'direct'], tests[m, p, 'rehearsal']) for m in models for p in (1, 2, 3)]
        print(f'  {name} · M4 practice {practice}/3 (excluded)')
        for condition in ('direct', 'rehearsal'):
            counts = [sum(tests[m, p, condition] for p in (1, 2, 3)) for m in models]
            print(f'    {condition:10} {sum(counts)}/9', *(f'{m}={n}/3' for m, n in zip(models, counts)))
        print(f'    Improved {pairs.count((False, True))}, regressed {pairs.count((True, False))}, '
              f'both passed {pairs.count((True, True))}, both failed {pairs.count((False, False))}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=ROOT, help='Exported evidence directory')
    report(parser.parse_args().root)
