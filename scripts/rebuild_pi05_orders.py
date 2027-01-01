#!/usr/bin/env python3
"""Rebuild the original six-task curriculum and all 21 continuation schedules.

Requires only NumPy. Exports unmodified 64-bit frame indices and an optional
episode-local CSV for one run. No robot images, weights, or credentials needed.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'results' / 'recipes'
BOUNDARY = 316717
BINS = ('near', 'mid', 'far')
POOLS = {'scale1400':1400, 'mixed5340':5340, 'scale10k':10000}
SEEDS = (8121,8123,8125)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inputs(spec, name):
    path = ROOT / name
    check(digest(path.read_bytes()) == spec['inputs_sha256'][name], f'Bad input hash: {name}')
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row['length'] = int(row['length'])
    return rows


def common(official):
    # Legacy dojo_common/inputs.py uses six-task blocks, not episode ID order.
    rng = np.random.default_rng(812)
    chunks = []
    start = 0
    for a,b in ((0,6),(6,18),(18,42),(42,90)):
        count = sum(r['length'] for r in official if a <= int(r['episode']) % 100 < b)
        chunks.append(start + rng.permutation(count))
        start += count
    check(start == BOUNDARY, 'Invalid number of official frames')
    chunks.append(rng.permutation(start)[:(-start) % 32])
    return np.concatenate(chunks)


def sample(rows):
    # The same seed and trajectory order as pi05/dec22/data/omni10k.py.
    start = np.cumsum([0]+[r['length'] for r in rows])
    rng = np.random.default_rng(8122)
    ids = []
    for group,n in zip(BINS,(11200,12800,8000)):
        indices = [i for i,r in enumerate(rows) if r['bin'] == group]
        count,extra = divmod(n,len(indices))
        for k,i in enumerate(rng.permutation(indices)):
            local = rng.choice(rows[i]['length'], count+int(k<extra), replace=False)
            ids.extend(start[i]+local)
    return rng.permutation(np.array(ids,dtype=np.int64))


def ratio_windows(rows, base):
    # Preserve the tie-break draws from dec22/pi/omni.py even when no extras remain.
    rng = np.random.default_rng(20261220)
    starts = np.cumsum([0]+[r['length'] for r in rows])
    saved = [[] for _ in rows]
    for i,offset in zip(np.searchsorted(starts[1:],base,side='right'),base):
        saved[i].append(offset)
    short,third,fourth = [],[],[]
    for name,n in zip(BINS,(5600,6400,4000)):
        ids = [k for k,r in enumerate(rows) if r['bin'] == name]
        counts = np.array([len(saved[i]) for i in ids])
        quotas = {}
        for k in (1,3,4):
            q, extra = divmod(n*k,len(ids))
            quota = np.full(len(ids),q)
            quota[np.lexsort((rng.random(len(ids)), -counts))[:extra]] += 1
            quotas[k] = quota
        for j,i in enumerate(ids):
            old = np.array(saved[i])
            short.extend(rng.permutation(old)[:quotas[1][j]])
            free = np.ones(rows[i]['length'],dtype=bool)
            free[old-starts[i]] = False
            new = starts[i]+rng.permutation(np.flatnonzero(free))
            a,b = quotas[3][j]-len(old), quotas[4][j]-len(old)
            third.extend(new[:a])
            fourth.extend(new[a:b])
    return base[np.isin(base,short)],rng.permutation(third),rng.permutation(fourth)


def schedules(spec, rows, official):
    parent = common(official).astype('<i8')
    check(digest(parent.tobytes()) == spec['common_order_sha256'], 'Bad common order')
    orders = {'common':parent}
    pools = {k:sample(rows[:n]) for k,n in POOLS.items()}
    short,third,fourth = ratio_windows(rows[:5340],pools['mixed5340'])
    base = np.random.default_rng(8123).permutation(BOUNDARY)[:64000]
    for seed in SEEDS:
        perm = np.arange(32000) if seed == 8121 else np.random.default_rng(seed).permutation(32000)
        control = base.reshape(-1,2)[perm].ravel()
        arms = {'official':control}
        for name,own in pools.items():
            arms[name] = control.copy()
            arms[name][1::2] = BOUNDARY + own[perm]
        even,odd = perm[perm%2==0]//2,perm[perm%2==1]//2
        for ratio in (25,75,100):
            arr = arms['mixed5340'].copy()
            if ratio == 25:
                arr[1::4] = BOUNDARY + short[even]
                arr[3::4] = base[3::4][odd]
            else:
                arr[2::4] = BOUNDARY + third[odd]
                arr[0::4] = base[::4][even] if ratio == 75 else BOUNDARY + fourth[even]
            arms[f'ratio{ratio}'] = arr
        for name,arr in arms.items():
            tag = f'{name}_s{seed}'
            values = arr.astype('<i8')
            record = spec['runs'][tag]
            check(digest(values.tobytes()) == record['order_sha256'], f'Order mismatch: {tag}')
            check(len(np.unique(values)) == 64000, f'Duplicate start: {tag}')
            count = (values >= BOUNDARY).reshape(-1,32).sum(axis=1)
            check(np.all(count == 32*record['percent']//100), f'Wrong batch ratio: {tag}')
            orders[tag] = values
    check(set(spec['runs']) == set(orders)-{'common'}, 'Incomplete schedules')
    return orders


def export_csv(path, order, official, omni):
    rows = official + omni
    starts = np.cumsum([0]+[r['length'] for r in rows])
    episodes = np.searchsorted(starts[1:],order,side='right')
    with path.open('x',encoding='utf-8',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('step','slot','dataset','episode','t','valid_actions'))
        for k,(frame,i) in enumerate(zip(order,episodes)):
            r = rows[i]
            t = int(frame-starts[i])
            source = 'robodojo' if i < len(official) else 'theomniusd'
            writer.writerow((k//32+1,k%32,source,r.get('source_id',r.get('episode')),t,
                             min(50,r['length']-t)))


def main():
    spec = json.loads((ROOT/'orders.json').read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--npz',type=Path, help='Create new archive with every global order.')
    p.add_argument('--csv',type=Path, help='Create new episode-local CSV for --run.')
    p.add_argument('--run',choices=['common',*spec['runs']],default='scale10k_s8121')
    args = p.parse_args()
    official = inputs(spec,'official.csv')
    omni = inputs(spec,'inventory.csv')
    check((len(official),len(omni)) == (540,10000), 'Episode count changed')
    orders = schedules(spec,omni,official)
    print('Verified original training order hashes for common + 21 continuations.')
    if args.csv:
        export_csv(args.csv,orders[args.run],official,omni)
    if args.npz:
        with args.npz.open('xb') as f:
            np.savez_compressed(f, **orders)


if __name__ == '__main__':
    main()
