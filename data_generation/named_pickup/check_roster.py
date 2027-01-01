"""Check table identities, target coverage and prompts before starting a simulator."""
import json
import hashlib
from collections import Counter
from pathlib import Path

ROSTER = Path(__file__).resolve().parent / 'roster'


def read(name):
    return json.loads((ROSTER / name).read_text())


def main():
    for rel, expected in read('manifest.json').items():
        f = ROSTER / Path(rel).name
        if hashlib.sha256(f.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Changed input: {f}')
    plan = read('plan.json')
    prompts = read('prompt_review.json')['accepted_instructions']
    refs = {r['asset']: r for r in read('assets.json')}
    assets = set(refs)
    # The shared inventory also contains the four microwave models used in Figure 8.
    rows = list(map(json.loads, (ROSTER / 'inventory.jsonl').read_text().splitlines()))
    inventory = {row['id']: row for row in rows}
    if len(inventory) != len(rows) or not assets <= inventory.keys():
        raise ValueError('Duplicate inventory IDs or missing pickup targets')
    for name, ref in refs.items():
        row = inventory[name]
        if (row['path'] != ref['file']
                or [b['path'] for b in row['bodies']] != ref['rigid_bodies']):
            raise ValueError(f"Unexpected file or body order for {name}")
    microwave = ROSTER.parents[2] / 'configs/microwave.json'
    entries = json.loads(microwave.read_text())['entry_points']
    ovens = {r['path'] for r in rows if r['category'] == 'Q127956'}
    if ovens != {entries[k] for k in ('M1', 'M2', 'M3', 'M4')}:
        raise ValueError('Microwave inventory and Figure 8 manifest disagree')
    groups, bank = read('groups.json'), read('grasp_bank.json')
    scenes, episodes = plan['scenes'], plan['episodes']
    if (len(scenes), len(episodes), len(assets)) != (4500, 9000, 68):
        raise ValueError('Unexpected roster counts')
    arms = Counter()
    seen = set()
    for index, layout in enumerate(scenes):
        names = layout['objects']
        sid = f'S{index+1:03d}'
        if (layout['scene'] != sid or len(names) != 10 or not set(names) <= assets
                or len({groups[name] for name in names}) != 10 or len(set(layout['targets'])) != 2):
            raise ValueError(f'Bad layout: {sid}')
        for letter, target, event in zip('AB', layout['targets'], episodes[2*index:2*index+2], strict=True):
            arm = event['arm_plan']
            if (event['episode'] != sid+letter or event['asset_id'] != target or target not in names
                    or event['prompt_draft'] != prompts[target] or arm not in ('left', 'right')
                    or not bank[target][str(int(arm == 'right'))]):
                raise ValueError(f'Bad task: {sid}{letter}')
            arms[arm] += 1
            seen.add(target)
    if seen != assets:
        raise ValueError('Incomplete target coverage')
    print(f'{len(scenes)} template tables, {len(seen)} target IDs, {dict(arms)} planned instructions.')


if __name__ == '__main__':
    main()
