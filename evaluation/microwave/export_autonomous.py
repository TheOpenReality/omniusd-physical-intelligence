"""Rebuild the public scoring evidence from an original autonomous-v4 run archive."""
import argparse
import csv
from hashlib import sha256
import io
import json
import lzma
from pathlib import Path

if __package__:
    from . import verify_autonomous as evidence
else:
    import verify_autonomous as evidence

SOURCE_SHA256 = '32f2705a710beb3effbffedc76290c7ce8e7cf8d95c61f2ca6c5c524b9c9f9bc'


def signals(rows):
    # Python's float representation round-trips every measured value.
    samples = [(r['t'], *r['food_xyz_m'], *r['center_xyz_m'], r['speed_m_s'], r['door_fraction'],
                *(int(r[k]) for k in evidence.FLAGS)) for r in rows]
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator='\n')
    for label, values in zip(evidence.FIELDS, zip(*samples, strict=True), strict=True):
        writer.writerow((label, *values))
    return stream.getvalue().encode('ascii')


def export(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    manifest = evidence.checked(source / 'SHA256SUMS', SOURCE_SHA256)
    hashes = {name: digest for digest, name in (line.split('  ./', 1) for line in manifest.decode().splitlines())}

    def read(name):
        return evidence.checked(source / name, hashes[name])

    evidence.checked(source / 'controller/grader.py', evidence.GRADER_SHA256)
    evidence.checked(Path(evidence.grader.__file__), evidence.GRADER_SHA256)
    plan_bytes = evidence.checked(source / 'plan.json', evidence.PLAN_SHA256)
    plan = json.loads(plan_bytes)
    files = {'plan.json': plan_bytes}
    memory_hashes = {name: digest for digest, name in
                     (line.split('  ', 1) for line in read('MEMORY.sha256').decode().splitlines())}
    for job in plan['practice']:
        for name in (f"memory/{job['channel']}.json", f"memory/{job['framework']}.txt"):
            files[name] = evidence.checked(source / name, memory_hashes[name])
    memos = {name: files[f'memory/{name}.txt'] for name in ('JustRUA', 'Open-RUA')}
    task = json.loads(read(plan['practice'][0]['id'] + '/policy/agent_config.json'))['instruction']
    audit = json.loads(read('reports/audit.json'))['trials']
    trials, prompts = [], {}
    for job, record in zip(plan['practice'] + plan['jobs'], audit, strict=True):
        channel, name, model = job['channel'], job['framework'], job['model']
        prefix = job['id'] + '/'
        run = json.loads(read(prefix + 'run.json'))
        xy = plan['practice_xy_m' if model == 'M4' else 'food_xy_m'][job['placement'] - 1]
        if (run['trial'] != job or any(record[k] != v for k, v in job.items())
                or run['source_sha256']['grader.py'] != evidence.GRADER_SHA256
                or run['grading'] != evidence.grading(model) or run['layout']['food_xy_m'] != xy
                or run['reference_hashes'] or run['features_hash']):
            raise ValueError(f'Run configuration mismatch in {channel}')

        memo = memos[name] if job['condition'] == 'rehearsal' else None
        memo_hash = sha256(memo).hexdigest() if memo else None
        instruction = task + ('\n' + memo.decode() if memo else '')
        policy = json.loads(read(prefix + 'policy/agent_config.json'))
        prompt = json.loads(read(prefix + 'exchange/001/request.json'))['prompt']
        base = prompt.replace(instruction, task, 1)
        key = name, model, job['placement']
        if (policy['instruction'] != instruction or instruction not in prompt
                or any(text.decode() in base for text in memos.values())
                or prompts.setdefault(key, base) != base
                or not run['autonomous_sha256'] == record['memory_sha256'] == memo_hash):
            raise ValueError(f'Memo assignment mismatch in {channel}')

        raw = read(prefix + 'trace.jsonl')
        rows = list(map(json.loads, raw.splitlines()))
        original = read(prefix + 'score.json')
        score = evidence.grader.grade(rows, **run['grading'])
        sensors = json.loads(read(prefix + 'observations/000/sensors.json'))
        reset = [run['layout'], rows[0], sensors, sha256(read(prefix + 'scene.usda')).hexdigest()]
        reset_hash = sha256(json.dumps(reset, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (score != json.loads(original) or record['trace_sha256'] != sha256(raw).hexdigest()
                or record['reset_sha256'] != reset_hash or record['controls'] != run['result']['actions']
                or any(score[k] != record[k] for k in ('success', 'failures', 'events_s', 'windows'))):
            raise ValueError(f'Archive evidence mismatch in {channel}')

        data = signals(rows)
        for row, public in zip(rows, evidence.ticks(data), strict=True):
            if any(row[k] != v for k, v in public.items()):
                raise ValueError(f'Lossy conversion in {channel}')
        files[f'traces/{channel}.csv.xz'] = lzma.compress(data)
        files[f'scores/{channel}.json'] = original
        trial = {k: record[k] for k in (*evidence.IDENTITY, 'decisions', 'images', 'controls',
                                         'reset_sha256', 'trace_sha256', 'memory_sha256')}
        feedback = files.get(f'memory/{channel}.json')
        trial.update(samples=score['samples'], success=int(score['success']), failures=' '.join(score['failures']),
                     csv_sha256=sha256(data).hexdigest(), score_sha256=sha256(original).hexdigest(),
                     feedback_sha256=sha256(feedback).hexdigest() if feedback else '')
        trials.append(trial)

    destination.mkdir(parents=True)
    for folder in ('traces', 'scores', 'memory'):
        (destination / folder).mkdir()
    for name, content in files.items():
        (destination / name).write_bytes(content)
    with (destination / 'trials.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=trials[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(trials)
    evidence.report(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Original run directory with SHA256SUMS')
    parser.add_argument('destination', type=Path, help='New directory for public evidence')
    args = parser.parse_args()
    export(args.source, args.destination)
