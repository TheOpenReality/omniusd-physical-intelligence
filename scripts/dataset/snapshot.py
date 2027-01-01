"""Check the pinned training snapshot, optionally obtaining missing files first."""
import argparse
import hashlib
from pathlib import Path
import re

MANIFEST = Path(__file__).resolve().parents[2] / 'configs/x5-10k.sha256'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('--repo')
    p.add_argument('--revision')
    args = p.parse_args()
    if bool(args.repo) != bool(args.revision) or (args.revision and not re.fullmatch('[a-f0-9]{40}', args.revision)):
        p.error('For download specify --repo and a full 40-character --revision together')
    root = args.dataset.resolve()
    entries = [line.split('  ', 1) for line in MANIFEST.read_text().splitlines()]
    pending = []
    for digest, name in entries:
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError(name)
        if not path.exists():
            pending.append(name)
            continue
        with path.open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() != digest:
                raise ValueError(f'Different file at {path}')
    if pending:
        if not args.repo:
            raise FileNotFoundError(f'{len(pending)} missing files, starting with {pending[0]}')
        from huggingface_hub import snapshot_download
        snapshot_download(args.repo, repo_type='dataset', revision=args.revision,
                          local_dir=root, allow_patterns=pending)
        for digest, name in entries:
            if name in pending:
                with (root / name).open('rb') as src:
                    if hashlib.file_digest(src, 'sha256').hexdigest() != digest:
                        raise ValueError(f'Different file at {root / name}')
    print(f'Checked {len(entries)} file hashes.')


if __name__ == '__main__':
    main()
