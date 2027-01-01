"""Stage the original scene-specific runtime from an external, trusted bundle."""
from pathlib import Path
import json, shutil, hashlib, os
import numpy as np
WORK = Path(os.environ['THEOMNIUSD_WORKDIR']).expanduser().resolve()
HERE = WORK / 'outputs/intern_bowls/collection'
ROOT = WORK / 'bowl_check'
SCENE = HERE / 'scenes'

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False) + '\n')

def prepare():
    if not (ROOT / 'bowl_asset_audit.json').is_file():
        raise FileNotFoundError(ROOT / 'bowl_asset_audit.json')
    SCENE.mkdir(parents=True, exist_ok=False)
    shutil.copy(ROOT / 'bowl_asset_audit.json', SCENE)
    shutil.copytree(ROOT / 'pilot/x5', SCENE / 'x5', dirs_exist_ok=True)
    for name, original in [('sugar', 'pilot'), ('rice', 'rice_pilot')]:
        base = ROOT / original
        native = read(base / 'source.json')
        assert all((sha(base / k) == v for k, v in native['output'].items()))
        for scale in [90, 100, 110]:
            output = SCENE / f'{name}_{scale}'
            output.mkdir(exist_ok=True)
            shape = base if scale == 100 else ROOT / f'research/adaptive/geometry/{original}_{scale}'
            if scale != 100:
                d = read(shape / 'derived.json')
                assert d['source'] == sha(base / 'source.json') and d['scale'] == scale / 100 and all((sha(shape / k) == v for k, v in d['sha'].items()))
            for k in native['output']:
                shutil.copy(shape / k, output)
            for k in ['audit.py', 'clearance.py', 'collect.py', 'export.py', 'render.py', 'render_raster.cpp', 'replay.py', 'robot.py', 'sim.py', 'trajectory.py']:
                shutil.copy(base / k, output)
            (output / 'model.py').write_text('from pathlib import Path\nROOT=Path(__file__).resolve().parent\n\ndef bowls():' + (base / 'model.py').read_text().split('def bowls():')[1].split('if __name__')[0])
            if not (output / 'x5').exists():
                (output / 'x5').symlink_to('../x5', target_is_directory=True)
            shutil.copy(base / 'source.json', output / 'source_native.json')
            ratio = scale / 100
            src = dict(native, native_sha=sha(base / 'source.json'), scale=ratio, kg=native['kg'] * ratio ** 3, bounds_mm=(np.array(native['bounds_mm']) * ratio).tolist(), com=(np.array(native['com']) * ratio).tolist(), inertia=(np.array(native['inertia']) * ratio ** 5).tolist(), output={k: sha(output / k) for k in native['output']})
            save(output / 'source.json', src)
if __name__ == '__main__':
    prepare()
