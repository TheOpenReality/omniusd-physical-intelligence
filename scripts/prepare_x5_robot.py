"""Verify authorized X5 resources and prepare the local cuRobo configuration."""
import argparse
import hashlib
import json
import os
from pathlib import Path

INDEX = Path(__file__).resolve().parents[1] / 'configs/Robots-x5.json'
REV = '7289160159f99f9a65d3dc56921b053e14676326'


def verify(path, item):
    if path.stat().st_size != item['size']:
        raise ValueError(f'Unexpected size: {path}')
    digest = hashlib.sha256() if 'lfs' in item else hashlib.sha1(f"blob {item['size']}\0".encode())
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != item.get('lfs', item)['oid']:
        raise ValueError(f'Unexpected file: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true', help='Download the pinned robot files from Hugging Face')
    parser.add_argument('--desktop', action='store_true', help='Also check or obtain the five desktop textures')
    parser.add_argument('--verify', action='store_true', help='Read only, including the generated configuration')
    args = parser.parse_args()
    if args.fetch and args.verify:
        parser.error('Choose fetch or verify')
    root = Path(os.environ['ROBODOJO_ROOT'])
    robot = Path(os.environ['X5_ROBOT_DIR'])
    items = json.loads(INDEX.read_text())
    if args.desktop:
        items.extend(json.loads(INDEX.with_name('desktop.json').read_text()))
    if args.fetch:
        from huggingface_hub import snapshot_download
        if robot.resolve() != (root / 'Assets/Robots/x5').resolve():
            parser.error('--fetch requires X5_ROBOT_DIR under the RoboDojo asset tree')
        missing = []
        for item in items:
            path = root / item['path']
            if path.exists():
                verify(path, item)
            else:
                missing.append(item['path'])
        if missing:
            snapshot_download('RoboDojo-Benchmark/RoboDojo', repo_type='dataset',
                              revision=REV, local_dir=root, allow_patterns=missing)
    for item in items:
        rel = Path(item['path'])
        if rel.is_relative_to('Assets/Robots/x5'):
            verify(robot / rel.relative_to('Assets/Robots/x5'), item)
        elif rel.is_relative_to('Assets/Material'):
            verify(root / rel, item)
        else:
            raise ValueError(rel)
    body = (robot / 'curobo_tmp.yml').read_text().replace('${ASSETS_PATH}/Assets/Robots/x5', str(robot))
    config = robot / 'curobo.yml'
    if not args.verify and not config.exists():
        with config.open('x') as f:
            f.write(body)
    if config.read_text() != body:
        raise ValueError(f'Check the paths in {config}')
    print(f'Checked {len(items)} X5 / scene files and cuRobo paths.')


if __name__ == '__main__':
    main()
