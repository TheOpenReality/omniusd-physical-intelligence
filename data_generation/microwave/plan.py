"""Generate the paired schedule for autonomous microwave rehearsal."""
import argparse
import itertools
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODELS = {'M1': 'side door', 'M2': 'latched side door', 'M3': 'drop-down door'}
FRAMEWORKS = tuple(json.loads((REPO / 'agents' / name / 'protocol.json').read_text())
                   for name in ('justrua', 'openrua'))


def trials():
    """Enumerate the source layout slots and the evaluation grid. Use schedule() for the actual run order."""
    for i in range(1, 4):
        yield dict(id=f'reference-M4-{i}', phase='reference', model='M4', placement=i)
    for spec in FRAMEWORKS:
        for model, placement, condition in itertools.product(MODELS, range(1, 4), spec['conditions']):
            framework = spec['framework']
            yield dict(id=f'{framework}-{model}-{placement}-{condition}', phase='evaluation',
                       model=model, placement=placement, framework=framework, condition=condition)


def schedule():
    practice, jobs = [], []
    for spec in FRAMEWORKS:
        name = spec['framework']
        for placement in range(1, 4):
            practice.append(dict(channel=f'{name[0]}{placement:02}', framework=name, phase='practice',
                                 model='M4', placement=placement, condition='practice', reference_ids=[],
                                 id=f'{name}-M4-{placement}-practice'))
    pool = {r['id']: r for r in trials() if r['phase']=='evaluation'}
    groups = [('Open-RUA','direct'), ('JustRUA','rehearsal'), ('Open-RUA','rehearsal'), ('JustRUA','direct')]
    for model in ('M3','M1','M2'):
        for block in range(4):
            for offset in range(3):
                name, condition = groups[(block + offset) % 4]
                job = pool.pop(f'{name}-{model}-{offset+1}-{condition}')
                job.update(channel=f'A{len(jobs)+1:02}', reference_ids=[])
                jobs.append(job)
    return dict(version='autonomous-v4', model='gpt-6.3-astra', effort='ultra',
                practice_xy_m=[[.250,-.338],[.226,-.350],[.274,-.326]],
                food_xy_m=[[.351,-.350],[.375,-.316],[.399,-.334]], practice=practice, jobs=jobs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Write a new autonomous plan in JSON')
    args = parser.parse_args()
    plan = schedule()
    if args.out:
        with args.out.open('x') as f:
            json.dump(plan, f, indent=2)
            f.write('\n')
    print(f"{len(plan['practice'])} M4 practices, {len(plan['jobs'])} evaluations in 18 pairs.")
