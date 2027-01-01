"""Process-local cache and Isaac Sim configuration for one run."""
import os
from pathlib import Path
import sys


def configure(root, channel):
    os.environ.update(RUA_WORK=str(root), RUA_CHANNEL=channel)
    cache = root / '.cache'
    for key, name in {
        'HOME': 'home', 'TMPDIR': 'tmp', 'XDG_CACHE_HOME': 'xdg',
        'XDG_DATA_HOME': 'data', 'XDG_CONFIG_HOME': 'config', 'XDG_STATE_HOME': 'state',
        'CUDA_CACHE_PATH': 'cuda', 'WARP_CACHE_PATH': 'warp', 'OPTIX_CACHE_PATH': 'optix',
        '__GL_SHADER_DISK_CACHE_PATH': 'glcache', 'TRITON_CACHE_DIR': 'triton',
        'TORCH_HOME': 'torch', 'HF_HOME': 'hf',
    }.items():
        path = cache / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)


def launch(out, cameras=False):
    from isaaclab.app import AppLauncher

    # AppLauncher splits kit_args on spaces. Keep filesystem paths as argv entries.
    name = 'renderer' if cameras else 'physics'
    lane = os.environ.get('RUA_KIT_LANE', os.environ['RUA_CHANNEL'])
    portable = Path(os.environ['RUA_WORK']) / '.cache/kit' / lane / name
    portable.mkdir(parents=True, exist_ok=True)
    sys.argv[1:] = ['--portable-root', str(portable), f'--/log/file={out}/{name}-kit.log']
    exts = Path(os.environ['CARB_APP_PATH']) / 'data/Kit/Isaac-Sim/5.1/exts/3'
    if exts.is_dir():
        sys.argv.extend(['--ext-folder', str(exts)])
    kit_args = ('--/renderer/multiGpu/enabled=false --/app/extensions/registryEnabled=false '
                '--/plugins/carb.tasking.plugin/threadCount=6')
    if cameras:
        from env.camera_manager.capture.render_sync import zero_delay_kit_args
        kit_args += ' --enable isaacsim.sensors.camera ' + zero_delay_kit_args()
    return AppLauncher(headless=True, enable_cameras=cameras, device='cuda:0', kit_args=kit_args).app
