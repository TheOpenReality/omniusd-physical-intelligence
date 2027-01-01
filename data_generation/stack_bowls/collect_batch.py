"""Collect matched layouts with a sugar bowl and a rice bowl."""
from pathlib import Path
import argparse, json, sys, os, subprocess, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
SOURCE = Path(__file__).resolve().parent

def layout(seed):
    rng = np.random.default_rng(seed)
    xy = np.column_stack(([rng.uniform(-0.275, -0.168), rng.uniform(-0.022, 0.022), rng.uniform(0.168, 0.275)], rng.uniform(-0.235, -0.14, 3)))
    return (xy, int(np.argmin(np.linalg.norm(xy[::2] - xy[1], axis=1))))

def save(p, v):
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(v, indent=2, allow_nan=False) + '\n')
    t.replace(p)

def plan(split, n, seedbase, preview):
    seeds = [[], []]
    for seed in range(seedbase, seedbase + 1000):
        xy, first = layout(seed)
        if len(seeds[first]) < n // 2:
            seeds[first].append(seed)
        if min(map(len, seeds)) == n // 2:
            break
    assert len(seeds[0]) == len(seeds[1]) == n // 2
    normal = np.array([40, 21, 12, 24, 38, 19, 10, 17, 38])
    assert sum(normal) == 219
    jobs = []
    for idx, seed in enumerate((s for p in zip(*seeds) for s in p)):
        xy, first = layout(seed)
        rng = np.random.default_rng(seed + 1000000)
        scale = [90, 100, 110][idx % 3] if split == 'pilot' else [100, 90, 110, 100, 90, 100, 100, 110][idx % 8]
        side_sign = (-1) ** ((idx // 2 + first) % 2)
        delta = rng.integers([2, 1, 0, 1, 1, 1, 0, 1, 2], [6, 4, 2, 4, 5, 4, 2, 4, 5]) * side_sign
        bearing = rng.choice(np.r_[-13:-1, 2:14], 2, replace=False).tolist()
        tilt = rng.choice(np.arange(-5, 7), 2, replace=False).tolist()
        pitch = (rng.integers(6, 15, 2) * rng.choice([-1, 1], 2)).tolist()
        yaw = (rng.integers(5, 12, 2) * rng.choice([-1, 1], 2)).tolist()
        for asset in ['sugar', 'rice']:
            collector = f'{asset}_{scale}'
            spec = dict(split=split, asset=asset, collector=collector, seed=seed, scale=scale / 100, first=first, xy=xy.tolist(), digest=None if preview else sha(SCENE / collector / 'source.json'), attempt=0, folder=f'{seed}_{asset}', tilt=tilt, bearing=bearing, phases=[(normal + delta).tolist(), (normal - delta).tolist()], pitch_peak_deg=pitch, yaw_peak_deg=yaw)
            backup = dict(spec, attempt=1, tilt=[2, -3], bearing=[-8, 8], phases=[normal.tolist()] * 2, pitch_peak_deg=[7, -7], yaw_peak_deg=[-6, 6])
            jobs.append([spec, backup])
    return jobs

def worker(pair):
    for spec in pair:
        f = DEST / spec['folder']
        f.mkdir()
        save(f / 'params.json', spec)
        start = time.time()
        with open(f / 'run.log', 'wb') as stream:
            sub = subprocess.run([sys.executable, '-Bu', str(SOURCE / 'dynamic.py'), str(f)], env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1'), stdout=stream, stderr=subprocess.STDOUT)
        if sub.returncode == 0:
            r = read(f / 'result.json')
        else:
            r = dict(spec, status='worker_error', trial={'frames': 0, 'failed': ['see run.log']})
        r.update(start=start, stop=time.time())
        if r['status'] == 'passed' and any((x['pinched_frames'] != x['frames'] for x in r['carry'])):
            r.update(status='carry_failed')
        if r['status'] != 'passed':
            failure = DEST / 'failed' / f"{spec['folder']}_{spec['attempt']}"
            r['failed_path'] = str(failure.relative_to(DEST))
            f.rename(failure)
        with LOCK:
            with (DEST / 'attempts.jsonl').open('a') as log:
                print(json.dumps(r), file=log)
            print(r['folder'], r['status'], r['trial']['failed'], r.get('replay_failed'), r.get('label_failed'), round(time.time() - start, 1), flush=True)
        if r['status'] in ['passed', 'worker_error']:
            break
    return r

def manifest(rows):
    return {r['folder']: {k: r[k] for k in ['asset', 'split', 'seed', 'folder']} for r in rows if r['status'] == 'passed'}
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate the first paired bowl batch with the original seeded sampler.')
    parser.add_argument('--pilot', action='store_true', help='Use four layouts for a scene check')
    parser.add_argument('--plan-only', action='store_true', help='Print the asset layout counts without running MuJoCo')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Do not disable the replay gates with -O.')
    pilot = args.pilot
    if not args.plan_only:
        from prepare import HERE, SCENE, read, sha
    jobs = plan('pilot', 4, 2026122370000, args.plan_only) if pilot else plan('train', 52, 2026122371000, args.plan_only) + plan('dev', 8, 2026122372000, args.plan_only)
    if args.plan_only:
        for split in ('pilot', 'train', 'dev'):
            subset = [p for p, b in jobs if p['split'] == split]
            if subset:
                print(split, 'layouts', len({p['seed'] for p in subset}), 'planned demonstrations', len(subset))
        sys.exit(0)
    DEST = HERE / 'pilot_v2' if pilot else HERE
    DEST.mkdir(parents=True, exist_ok=True)
    LOCK = threading.Lock()
    assert not (DEST / 'plan.json').exists()
    (DEST / 'failed').mkdir()
    save(DEST / 'plan.json', jobs)
    hashes = {str(f.relative_to(HERE)): sha(f) for f in SCENE.rglob('*') if f.is_file() and f.suffix not in ('.so', '.pyc')}
    hashes.update({'src/' + f.name: sha(f) for f in SOURCE.glob('*.py')})
    save(DEST / 'lock.json', hashes)
    save(DEST / 'self.planned.json', manifest([dict(j[0], status='passed') for j in jobs]))
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        ids = {pool.submit(worker, specs): i for i, specs in enumerate(jobs)}
        done = {}
        for f in as_completed(ids):
            done[ids[f]] = f.result()
            rows = [done[i] for i in sorted(done)]
            save(DEST / 'self.partial.json', manifest(rows))
    save(DEST / 'records.json', rows)
    save(DEST / 'duration.json', dict(start=t0, end=time.time(), seconds=time.time() - t0, workers=args.workers))
    assert all((r['status'] == 'passed' for r in rows))
    save(DEST / 'self.json', manifest(rows))
