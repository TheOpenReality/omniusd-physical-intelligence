"""Resolve a paired trial and expose only the assigned rehearsal text."""
from hashlib import sha256
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from data_generation.microwave.plan import schedule

ARCHIVE = REPO / 'results/microwave/autonomous'


def assigned(root, channel):
    plan = json.loads((root / 'plan.json').read_text())
    if plan != schedule():
        raise ValueError('The experiment plan differs from autonomous-v4')
    job, = (j for j in plan['practice'] + plan['jobs'] if j['channel'] == channel)
    coords = plan['practice_xy_m' if job['phase'] == 'practice' else 'food_xy_m']
    return job, coords[job['placement'] - 1], channel


def memory(root, job):
    if job['phase'] == 'practice':
        if (root / 'MEMORY.sha256').exists():
            raise ValueError('Practice has closed for this run')
        return ''
    frozen = (root / 'MEMORY.sha256').read_text().splitlines()
    if job['condition'] == 'direct':
        return ''
    name = f"memory/{job['framework']}.txt"
    content = (root / name).read_bytes()
    if not content.strip() or sha256(content).hexdigest() + '  ' + name not in frozen:
        raise ValueError('Missing or changed rehearsal text')
    return content.decode('utf-8')
