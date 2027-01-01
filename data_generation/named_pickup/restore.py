"""Provision the seed plan, with byte integrity checks and no clobber."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

SEED = Path(__file__).resolve().parent / "roster"


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f'Missing or mismatched input: {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', type=Path, default=os.environ.get("THEOMNIUSD_WORKDIR"))
    ap.add_argument('--verify', action='store_true', help='Read-only verification after restore')
    ap.add_argument('--assets', action='store_true', help='Also verify the 68 USD entry points and X5 URDF')
    args = ap.parse_args()
    if not args.base:
        ap.error('Set THEOMNIUSD_WORKDIR or supply --base')
    base = args.base.resolve()
    files = []
    for relative, fingerprint in json.loads((SEED / 'manifest.json').read_text()).items():
        dest = base / relative
        if dest.resolve()!=dest or not dest.is_relative_to(base/'outputs'):
            raise ValueError(f'Cannot install outside regular output directories: {dest}')
        source = SEED / dest.name
        verify(source, fingerprint)
        if args.verify or dest.exists():
            verify(dest, fingerprint)
        else:
            files.append((source, dest, fingerprint))
    for src, dest, fingerprint in files:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
            tmp.write(src.read_bytes())
            tmp.flush()
            os.link(tmp.name, dest)
        verify(dest, fingerprint)
    print(f'Verified six seed metadata files. Restored {len(files)} files.')
    if args.assets:
        paths = json.loads((SEED/'assets.json').read_text())
        if len(paths)!=68:
            raise ValueError('Wrong number of target assets')
        usd = Path(os.environ.get('USDROOT', base / 'assets/TheOmniUSD-100k'))
        for asset in paths:
            path = usd / asset['file']
            verify(path, asset['sha256'])
            verify(path.parent / 'runnables/physics/physx.usda', asset['physics_sha256'])
        dojo = Path(os.environ.get('ROBODOJO_ROOT', base / 'RoboDojo'))
        robot = Path(os.environ.get('X5_ROBOT_DIR', dojo / 'Assets/Robots/x5')) / 'X5A.urdf'
        if not robot.is_file():
            raise FileNotFoundError(robot)
        print('68 USD entry points and X5 robot found. Textures and physics need the simulation smoke test.')


if __name__=='__main__':
    main()
