"""Build paired finite sampling orders up front. D=official, O=self stack, P=self pickup."""
import json, hashlib, random, collections
from pathlib import Path
from zipfile import ZipFile

RECIPE = json.loads(Path(__file__).with_name("recipe.json").read_text())
PICKUP_PER_EPOCH = [1280, 1280, 1280, 1280, 1200, 1120, 960, 800, 440, 0]
STACK_PER_EPOCH = [2160] * 5 + [2640, 3120, 3600, 4080, 4560]

def serialize(data):
    return json.dumps(data, ensure_ascii=False, separators=(',', ':')).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_once(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Refusing to replace {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(raw)


def restore(archive):
    """Restore only the six pinned manifests into the external workspace."""
    from paths import FULL
    with ZipFile(archive) as bundle:
        entries = {name: bundle.read(name) for name in RECIPE['source_sha256']}
    if {k: digest(v) for k, v in entries.items()} != RECIPE['source_sha256']:
        raise ValueError('Frozen manifest digest mismatch.')
    for name, raw in entries.items():
        write_once(FULL / name, raw)
    print('Verified and restored six schedule inputs.')


def build():
    from paths import FULL as F
    for path, expected in RECIPE['source_sha256'].items():
        if digest((F / path).read_bytes()) != expected:
            raise ValueError(f'Changed input: {path}')
    D = json.loads((F / 'official/windows.json').read_text())
    O = json.loads((F / 'omni/rows.json').read_text())
    P = [json.loads(line) for line in (F / 'pickup/train.jsonl').open()]
    D = [x for x in D if x['split'] == 'train']
    assert len(D) == 5760 and len(O) == 4733 and (len(P) == 9626)
    assert all((r['sample_id'] == i and r['split'] == 'train' for rows in (O, P, D) for i, r in enumerate(rows)))
    assert len({r['episode'] for r in D}) == 540 and all((r['episode'] % 100 < 90 for r in D))
    assert len({r['source_id'] for r in P}) == len(P)

    orders([r['task'] for r in D], F / 'plans')


def verify():
    tasks = [task for task, size in RECIPE['official_task_runs'] for _ in range(size)]
    orders(tasks)


def orders(tasks, output=None):
    rng = random.Random(7312026)

    def draw(allids, n):
        ids = list(allids)
        out = []
        while len(out) < n:
            rng.shuffle(ids)
            out.extend(ids[:n - len(out)])
        return out
    S = [('D', i) for i in draw(range(len(tasks)), 5760)]
    arms = {k: [] for k in 'ABC'}
    pn = PICKUP_PER_EPOCH
    n30 = STACK_PER_EPOCH
    assert sum(pn) == 9640
    opool = iter(draw(range(4733), 4760))
    ppool = iter(draw(range(9626), 9640))
    for e in range(10):
        groups = {k: [i for i, task in enumerate(tasks) if task == k] for k in (2, 10, 17, 18, 27, 30)}
        bowls = draw(groups[30], n30[e])
        other = sum([draw(groups[k], (5760 - n30[e]) // 5) for k in groups if k != 30], [])
        rng.shuffle(other)
        if e == 1:
            used = {i for t, i in arms['C'] if t == 'D'}
            for lst in (bowls, other):
                lst.sort(key=lambda x: x not in used)
        rows = []
        for official, tag, n, pool in [(bowls, 'O', 1440 - pn[e], opool), (other, 'P', pn[e], ppool)]:
            for i, idx in enumerate(official):
                a = ('D', idx)
                c = (tag, next(pool)) if i < n else a
                b = c if i < n * 2 // 5 else a
                rows.append((a, b, c))
        rng.shuffle(rows)
        for j, k in enumerate('ABC'):
            arms[k] += [r[j] for r in rows]
    plans = {'S': S, **arms}
    stats = {}
    for k, data in plans.items():
        assert len(data) == (5760 if k == 'S' else 57600)
        stats[k] = {'samples': len(data), 'counts': dict(collections.Counter((s for s, i in data))), 'unique': {s: len({i for z, i in data if z == s}) for s in 'DOP'}, 'sha256': digest(serialize(data))}
    assert stats['C']['unique'] == dict(D=5760, O=4733, P=9626)
    assert stats['B']['counts'] == dict(D=51840, O=1904, P=3856)
    assert stats['C']['counts'] == dict(D=43200, O=4760, P=9640)
    meta = dict(created='2026-12-24', seed=7312026, noise=826292, arms=stats, stages=dict(pickup_C=pn, stack_each=n30), abs_budget='S is common. 10% and 25% apply to post-adaptation windows only. Equal windows and steps, nested replacements. C primary; B secondary.', checks='Pause nonfinite, missing expected gradients, repeated extreme spikes or persistent validation regression. No best-layout or best-checkpoint selection.', sources=RECIPE['source_sha256'])
    if stats != RECIPE['stages'] or digest(serialize(meta)) != RECIPE['schedule_sha256']:
        raise ValueError('Rebuilt schedule differs from the experiment.')
    if output:
        for stage, rows in plans.items():
            write_once(output / f'{stage}.json', serialize(rows))
        write_once(output / 'schedule.json', serialize(meta))
    print('Verified', sum(len(rows) for rows in plans.values()), 'window positions across S/A/B/C.')
