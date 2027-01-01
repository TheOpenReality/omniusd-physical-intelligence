"""Standalone PhysX stage. Keep the rendering app separate from the physics dispatcher."""
import os,sys,time,json,importlib.util
from pathlib import Path
from isaaclab.app import AppLauncher
import argparse
p=argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
lane=int(os.environ['PICKUP_EVAL_GPU'])
args=p.parse_args(['--headless','--experience',str(Path(os.environ['ROBODOJO_ROOT'])/'third_party/IsaacLab/apps/isaaclab.python.headless.kit'),'--device',f'cuda:{lane}'])
tmp=Path(os.environ['TMPDIR'])/('omniusd_named_'+os.environ['OMNI_NODE']+'_'+str(lane)+'_job'+os.environ.get('X5_SUBLANE','0'))
args.kit_args=f"--portable-root {tmp}/solver --/physics/physxDispatcher=true --/persistent/physics/numThreads=0 --/plugins/carb.tasking.plugin/threadCount=6"
app=AppLauncher(args).app
import carb,omni.physx
from omni.physx.bindings._physx import SETTING_UPDATE_TO_USD
carb.settings.get_settings().set(SETTING_UPDATE_TO_USD,False)
import faulthandler,signal
faulthandler.register(signal.SIGUSR1,all_threads=True)
here=Path(__file__).resolve().parent
def load(name):
    spec=importlib.util.spec_from_file_location(name,here/(name+'.py'))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod
rc=1
try:
    for i in range(5):app.update()
    print('SOLVER_READY',flush=True)
    load('physics')
    load('quality')
    collect=load('collect')
    os.environ['X5_PHYSICS_ONLY']='1'
    rc=0
    for table in os.environ['NAMED_TABLES'].split(','):
        try:
            if not collect.run(app,int(table)):rc=2
        except Exception:
            import traceback
            traceback.print_exc();rc=2
        finally:
            folder=collect.D/f'scenes/S{int(table):03d}';folder.mkdir(exist_ok=True)
            (folder/('finished_'+os.environ['EXP_TOKEN'])).write_text('done')
except BaseException:
    import traceback
    traceback.print_exc()
    rc=1
print('NAMED_EXIT',rc,flush=True)
app.close(skip_cleanup=True)
os._exit(rc)
