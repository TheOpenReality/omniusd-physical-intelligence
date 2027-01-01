"""Run the v1 RTX camera checks after the renderer has supplied complete buffers."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys
import time
import traceback

from isaaclab.app import AppLauncher
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args, zero_delay_active

gpu = int(os.environ["PICKUP_EVAL_GPU"])
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args(["--headless", "--enable_cameras", "--device", f"cuda:{gpu}"])
local = Path(os.environ["TMPDIR"]) / f"omniusd_named_{os.environ['OMNI_NODE']}_{gpu}"
local.mkdir(exist_ok=True)
texture_limit = "" if os.environ.get("X5_APPEARANCE") == "dojo" else (
    "--/rtx-transient/resourcemanager/maxTextureResolution=1024 ")
args.kit_args = (
    "--enable isaacsim.sensors.camera --/renderer/multiGpu/enabled=false "
    "--/plugins/carb.tasking.plugin/threadCount=10 --/rtx/post/dlss/execMode=2 "
    f"{texture_limit}"
    "--/physics/physxDispatcher=true --/persistent/physics/numThreads=0 "
    f"--portable-root {local}/kit --/physics/useLocalMeshCache=false "
    "--/app/viewport/grid/enabled=false --/app/viewport/axis/enabled=false"
)
add_zero_delay_kit_args(args)
app = AppLauncher(args).app
rc = 1
try:
    import carb
    from omni.physx.bindings._physx import SETTING_UPDATE_TO_USD
    settings = carb.settings.get_settings()
    settings.set(SETTING_UPDATE_TO_USD, False)
    assert zero_delay_active()
    assert settings.get("/renderer/activeGpu") == settings.get("/physics/cudaDevice") == gpu
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(os.environ["GEN"]) / "named9000")]
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    base = Path(os.environ["GEN"])
    for name in ("physics", "quality", "collect"):
        load(name, base / "named9000" / (name + ".py"))
    load("paired_camera", base / "named_far400/cameras.py")
    rc = load("render_pair", base / "paired_v2/render_pair.py").run(app)
except BaseException:
    traceback.print_exc()
print("NAMED_EXIT", rc, flush=True)
app.close(skip_cleanup=True)
os._exit(rc)
