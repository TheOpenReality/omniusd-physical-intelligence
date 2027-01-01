"""Recompute Figure 7(c) and score new matched RoboDojo episode reports."""
from argparse import ArgumentParser
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

ROUNDS = {
    "main": (2026122422, 25, "PABC", "eval", "full"),
    "repeat": (2026122501, 10, "PAC", "night/eval_extra", "w1"),
}
HERE = Path(__file__).resolve().parent


def summarize(batch, scores):
    _, n, arms, _, _ = ROUNDS[batch]
    for arm in arms:
        hits = sum(scores[arm])
        print(f'{batch} {arm}: {hits}/{n} ({100 * hits / n:.2f}%)')
    for arm in ('A', 'P'):
        differences = [int(c) - int(other) for c, other in zip(scores['C'], scores[arm])]
        print(f'  C vs {arm}: {differences.count(1)} wins, {differences.count(-1)} losses')


def native_scores(read, batch, hashes=None):
    """Read original files with no simulator, network or feature-cache access."""
    seed, n, arms, _, _ = ROUNDS[batch]
    scores = {}
    for arm in arms:
        prefix = f'{arm}/stack_bowls_random/'
        run = json.loads(read(prefix + 'run.json'))
        if (run['tag'], run['seed'], run['count'], run['task']) != (
            arm, seed, n, 'stack_bowls_random'
        ):
            raise ValueError(f'Unexpected run for {batch} {arm}')
        if hashes and run['sha256'] != hashes[arm]:
            raise ValueError(f'Checkpoint digest mismatch for {arm}')
        details = json.loads(read(prefix + 'official.json'))['details']
        if set(details) != set(map(str, range(n))):
            raise ValueError(f'Expected {n} matched layouts for {arm}.')
        scores[arm] = []
        for i in range(n):
            record = details[str(i)]
            if record['layout_id'] != i or type(record['success']) is not bool:
                raise ValueError(f'Bad native result for {arm}, layout {i}.')
            scores[arm].append(record['success'])
    return scores


def verify(archive):
    receipt = json.loads((HERE / 'evidence.json').read_bytes())
    data = (HERE / 'paired.csv').read_bytes()
    if hashlib.sha256(data).hexdigest() != receipt['paired.csv']:
        raise ValueError('Figure 7(c) score table changed.')
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    count = 0
    if archive and hashlib.sha256(archive.read_bytes()).hexdigest() != receipt['IW-full-final.zip']:
        raise ValueError('Unexpected experiment archive.')
    for batch, (_, n, arms, root, name) in ROUNDS.items():
        matched = [r for r in rows if r['batch'] == batch]
        if [int(r['layout']) for r in matched] != list(range(n)):
            raise ValueError(f'Incomplete {batch} table.')
        scores = {arm: [int(row[arm]) for row in matched] for arm in arms}
        if archive:
            with ZipFile(archive) as bundle:
                def read_run(path):
                    return bundle.read(f'{root}/runs/{name}/{path}')

                native = native_scores(read_run, batch, receipt['checkpoint_sha256'])
                raw = bundle.read(f'{root}/review/{name}/paired.csv')
                if (hashlib.sha256(raw).hexdigest() != receipt['batches'][batch]['paired_sha256']
                        or scores != native):
                    raise ValueError(f'Mismatch with original {batch} results.')
        summarize(batch, scores)
        count += len(arms) * n
    print(f'Verified {count} outcomes on 35 layouts.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('verify', help='Recompute the published scores.')
    check.add_argument('--archive', type=Path, help='Also check the private IW-full-final.zip.')
    for name in ROUNDS:
        new = commands.add_parser(name, help='Score a directory of native evaluator results.')
        new.add_argument('directory', type=Path)
    args = parser.parse_args()
    if args.command == 'verify':
        verify(args.archive)
    else:
        summarize(args.command, native_scores(lambda p: (args.directory / p).read_bytes(),
                                               args.command))
