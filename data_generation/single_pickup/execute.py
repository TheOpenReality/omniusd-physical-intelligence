"""Single local Isaac Sim session for acquisition or an ACT rollout."""
import os, sys, pathlib, time, argparse, json
from isaaclab.app import AppLauncher
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args, zero_delay_active
job = sys.argv[1]
if job == "policy" and os.environ.get("ACT_RETEST_KIT"):
    # The independent panel was calibrated with a fresh, offline Kit profile.
    kit = pathlib.Path(os.environ["ACT_RETEST_KIT"])
    kit.mkdir(parents=True, exist_ok=True)
    sys.argv[1:] = ["--portable-root", str(kit), f"--/log/file={kit}/evaluation.log"]
    extensions = pathlib.Path(os.environ["CARB_APP_PATH"]) / "data/Kit/Isaac-Sim/5.1/exts/3"
    if extensions.is_dir():
        sys.argv.extend(["--ext-folder", str(extensions)])
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
evaluation_gpu = os.environ.get("PICKUP_EVAL_GPU")
device = "cuda:0" if evaluation_gpu is None else f"cuda:{int(evaluation_gpu)}"
args = parser.parse_args(["--headless","--enable_cameras","--device",device])
args.kit_args = "--enable isaacsim.sensors.camera --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=8 --/rtx/post/dlss/execMode=2 --/rtx-transient/resourcemanager/maxTextureResolution=1024"
if job == "policy" and os.environ.get("ACT_RETEST_KIT"):
    args.kit_args += " --/app/extensions/registryEnabled=false"
if os.environ.get("PICKUP_THREADS"):
    n=int(os.environ["PICKUP_THREADS"])
    assert n>=0
    native="true" if os.environ.get("PICKUP_DISPATCH")=="native" else "false"
    args.kit_args+=f" --/physics/physxDispatcher={native} --/persistent/physics/numThreads={n}"
if os.environ.get("PICKUP_TASKS"):
    tasks=int(os.environ["PICKUP_TASKS"])
    assert tasks>=2
    args.kit_args=args.kit_args.replace('threadCount=8',f'threadCount={tasks}')
add_zero_delay_kit_args(args)
app=AppLauncher(args).app
import omni.usd, omni.physx, omni.timeline, omni.physics.tensors as tensors
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf, Sdf, UsdShade, UsdLux, PhysicsSchemaTools
import numpy as np
from isaacsim.core.api import SimulationContext
import omni.replicator.core as rep
for _ in range(5):
    app.update()
if not zero_delay_active():
    raise RuntimeError("RoboDojo zero-delay rendering is required")
if job in ("render", "policy"):
    start = time.monotonic()
    while time.monotonic() - start < 6:
        app.update()

def collect():
    from pathlib import Path
    out = Path(os.environ["OUT"])
    stages = {"raw": (), "replay": ("raw",), "render": ("raw", "replay")}
    trials = []
    for group in ("target", "test", "omni"):
        rows = json.loads((out / "plan" / f"{group}_0_0_0.json").read_text())
        if group != "omni" and not all(r.get("planned") for r in rows):
            raise RuntimeError("The YCB plan must cover all 80 layouts per split")
        for row in rows:
            stem = row["stem"]
            if not row.get("planned") or (group == "test" and job != "raw"):
                continue
            if all(json.loads((out / "audit" / f"{s}_{stem}.json").read_text())["passed"]
                   for s in stages[job]):
                trials.append(stem)
    import runpy
    source = "render.py" if job == "render" else "simulate.py"
    module = runpy.run_path(os.path.join(os.environ["GEN"], source))
    module["run"](app, {"trials": trials, "replay": job == "replay"})
    for stem in trials:
        path = out / "video" / stem / "scene.json" if job == "render" else out / job / f"{stem}.npz"
        if not path.exists():
            raise FileNotFoundError(path)


try:
    if job == "policy":
        import carb
        from omni.physx.bindings._physx import SETTING_UPDATE_TO_USD
        import runpy
        carb.settings.get_settings().set_bool(SETTING_UPDATE_TO_USD, False)
        run = runpy.run_path(os.path.join(os.environ["ACT_EVAL"], "rollout.py"))["run"]
        run(app, json.loads(pathlib.Path(os.environ["ACT_REQUEST"]).read_text()))
    else:
        collect()
except Exception:
    # Kit can exit the process from close(), hiding the original exception.
    import traceback
    traceback.print_exc()
    sys.stderr.flush()
    raise
finally:
    app.close(skip_cleanup=True)
