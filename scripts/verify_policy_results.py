#!/usr/bin/env python3
"""Audit legacy score grids. ACT here uses fixed 20k weights, separate from Figure 7(b)."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'results' / 'paired'
SEEDS = (8121, 8123, 8125)
# Keys relative to the external experiment output root. Do not export target names or text.
SOURCES = {
    'dojo': ['policy_evidence_20261221/robodojo/analysis/episodes.csv'],
    'dual': ['pi05_check/dec22/fresh_repeats/report_b/trials.csv'],
    'act': ['act_ycb/volume/report/test/episodes.csv', 'act_ycb/cross_side/report/test/episodes.csv'],
    'act_new': ['act_ycb/fresh_ycb/report/episodes.csv'],
}
# Primary columns, counts per training seed, and expected paired gains and losses.
EXPERIMENTS = {
    'dojo': (150, 'official', 'mixed5340', 61, 14, {
        'official': (13,14,10), 'scale1400': (28,19,25), 'mixed5340': (32,26,26),
        'scale10k': (26,25,24), 'ratio25': (21,28,22), 'ratio75': (32,29,25),
        'ratio100': (27,26,28),
    }),
    'dual': (30, 'control', 'mixed', 11, 6, {
        'control': (3,2,1), 'mixed': (3,3,5),
    }),
    'act': (80, '30', '100', 22, 3, {
        '0': (1,2,1), '30': (2,0,3), '60': (6,5,5), '100': (9,11,4),
        'same_side': (3,1,4), 'cross_side': (5,5,1),
    }),
    'act_new': (80, '30', '100', 35, 5, {
        '0': (2,1,0), '30': (2,2,4), '60': (11,5,12), '100': (11,16,11),
        'same_side': (4,7,7), 'cross_side': (7,7,5),
    }),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def grid(exp):
    n = EXPERIMENTS[exp][0]
    for i in range(n):
        for seed in SEEDS:
            for branch in ('AB' if exp == 'dual' else '-'):
                yield (str(i), str(seed), branch)


def extract(root):
    """Validate pair identities at the source, then remove paths, prompts and asset IDs."""
    manifest, payloads, weights, poses = {}, {}, {}, set()
    for exp, files in SOURCES.items():
        expected = EXPERIMENTS[exp][-1]
        cells, identity, layouts = {}, {}, set()
        for rel in files:
            data = (root / rel).read_bytes()
            manifest[rel] = sha(data)
            for row in csv.DictReader(io.StringIO(data.decode('utf-8-sig'))):
                seed, branch = row['training_seed'], '-'
                if exp == 'dojo':
                    layout = (int(row['seed']), int(row['layout_id']))
                    fields = ('layout_sha','target','instruction','depth_bin')
                    group, value = row['variant'], row['success']
                    check(0 < int(row['steps']) <= 200, 'Unexpected episode length')
                elif exp == 'dual':
                    layout, branch = row['scene'], row['order']
                    fields = ('target','prompt','other_target')
                    group, value = row['group'], row['success']
                    check(row['subset'] == 'held_layout', 'Unexpected split')
                else:
                    layout = row['stem']
                    fields = ('asset','seed','side')
                    group, value = row.get('condition', row['size']), row['passed']
                    key = (seed, group)
                    check(row['step'] == '20000' and row['mode'] == 'smooth20' and
                          row['frames'] == '160' and row['split'] == 'test', 'ACT protocol')
                    check((value == '1') == (row['stage'] == 'success'), 'ACT success flag')
                    check(weights.setdefault(key,row['weight_sha256']) == row['weight_sha256'],
                          'ACT checkpoint changed between layouts')
                ident = tuple(row[f] for f in fields)
                check(all(ident) and identity.setdefault((layout,branch),ident) == ident,
                      'Unmatched layout or prompt')
                key = (layout,seed,branch,group)
                check(key not in cells and group in expected, 'Duplicate or unknown condition')
                check(value in ('0','1'), 'Non-binary outcome')
                cells[key] = value
                layouts.add(layout)
        ordered = sorted(layouts)
        if exp == 'dojo':
            check(Counter(s for s,i in ordered) == {0:50,1:50,2:50}, 'Unexpected scene counts')
            check(len({v[0] for v in identity.values()}) == 150, 'Duplicate layout hash')
        elif exp.startswith('act'):
            assets = [identity[k,'-'][0] for k in ordered]
            check(len(assets) == 80 and len(set(assets)) == 4 and assets == sorted(assets)
                  and set(Counter(assets).values()) == {20}, 'ACT object strata')
            check(not layouts & poses, 'Repeated ACT pose')
            poses.update(layouts)
        check(len(ordered) == EXPERIMENTS[exp][0], 'Unexpected layout count')
        output = io.StringIO()
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(['layout','training_seed','branch',*expected])
        for i,seed,branch in grid(exp):
            k = ordered[int(i)]
            writer.writerow([i,seed,branch,*(cells.pop((k,seed,branch,g)) for g in expected)])
        check(not cells, 'Unexpected unmatched episodes')
        payloads[exp+'.csv'] = output.getvalue().encode()
    check(len(set(weights.values())) == 18, 'Unexpected ACT weights')
    return {'sources_sha256':manifest, 'csv_sha256':{k:sha(v) for k,v in payloads.items()}}, payloads


def interval(exp, totals, n):
    """Match original resampling code. Resample layouts jointly over all seeds and branches."""
    import numpy as np
    x = np.array(totals)
    if exp.startswith('act'):
        rng = np.random.default_rng(20261221)
        ix = np.hstack([rng.choice(np.arange(i,i+20), size=(20000,20))
                        for i in range(0,80,20)])
    elif exp == 'dojo':
        ix = np.random.default_rng(20261221).integers(150,size=(10000,150))
    else:
        ix = np.random.default_rng(4201).integers(30,size=(20000,30))
    lo,hi = np.percentile(x[ix].sum(axis=1)*100./n, [2.5,97.5])
    return f', 95% paired CI [{lo:+.2f}, {hi:+.2f}] pp'


def verify(exp, data, bootstrap):
    n, ref, treatment, gained, lost, expected = EXPERIMENTS[exp]
    rows = list(csv.reader(io.StringIO(data.decode())))
    header = ['layout','training_seed','branch',*expected]
    check(rows and rows[0] == header, 'Invalid columns')
    check([r[:3] for r in rows[1:]] == list(map(list,grid(exp))), 'Unpaired or missing row')
    check(all(len(r) == len(header) and set(r[3:]) <= {'0','1'} for r in rows[1:]),
          'Invalid score')
    scores = [dict(zip(header,r)) for r in rows[1:]]
    print(f'\n{exp}    {n} layouts    {len(scores)*len(expected)} episodes')
    for name, values in expected.items():
        counts = tuple(sum(int(r[name]) for r in scores if r['training_seed'] == str(s))
                       for s in SEEDS)
        check(counts == values, f'{name} seed mismatch: {counts}')
        print(f'  {name:<12} {sum(counts):3}/{len(scores):3}   {sum(counts)/len(scores):6.2%}    {counts}')
    diff = [int(r[treatment])-int(r[ref]) for r in scores]
    check((diff.count(1), diff.count(-1)) == (gained,lost), 'Pair counts changed')
    totals = [0]*n
    for r,d in zip(scores,diff):
        totals[int(r['layout'])] += d
    extra = interval(exp,totals,len(scores)) if bootstrap else ''
    print(f'  {treatment} - {ref}    +{gained} / -{lost}    {sum(diff)*100/len(scores):+.2f} pp{extra}')
    return len(scores)*len(expected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bootstrap',action='store_true',help='Reproduce clustered intervals using NumPy.')
    p.add_argument('--source',type=Path,help='Compare with original reports in an outputs directory.')
    args = p.parse_args()
    manifest = json.loads((DATA/'provenance.json').read_text())
    if args.source:
        derived, _ = extract(args.source)
        check(derived == manifest, 'Historical raw CSV bytes or derived score grids changed')
        print('Original report hashes, pairing and re-extracted scores agree.')
    total = 0
    for name in EXPERIMENTS:
        filename = name+'.csv'
        data = (DATA/filename).read_bytes()
        check(sha(data) == manifest['csv_sha256'][filename], f'Bad hash: {filename}')
        total += verify(name,data,args.bootstrap)
    print(f'\nVerified {total} score entries. No simulation or training was run.')


if __name__ == '__main__':
    main()
