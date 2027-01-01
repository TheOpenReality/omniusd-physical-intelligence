"""Start the native RoboDojo X5 client using a separate simulator interpreter."""
import asyncio
import json
import os
from pathlib import Path
import sys
import uuid

from records import HERE, TASK, stage

sys.path.insert(1, str(HERE.parent))
from sim_device import simulator_gpu


async def run(args, url):
    cfg = stage(args.phase)
    suite = args.out / "dojo"
    info = f"ckpt_name={args.arm},action_type=joint"
    run_id = uuid.uuid4().hex
    native = (Path(f"dojo/eval_result/RoboDojo/{TASK}/InternW0_delta/arx_x5") /
              f"{cfg['seed']}_{info}" / run_id)
    (args.out / "native").symlink_to(native)
    python = args.sim_python.absolute()  # Preserve the interpreter's virtual environment.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=simulator_gpu(args.sim_device),
               EVAL_NUM=str(len(cfg["primary"])), ROBODOJO_ROOT=str(suite),
               ROBODOJO_RUN_ID=run_id, ROBODOJO_MAX_BASH_RETRIES="0", PYTHONDONTWRITEBYTECODE="1",
               PATH=f"{python.parent}:{os.environ['PATH']}", PYTHONPATH=f"{suite}:{suite / 'XPolicyLab'}")
    kit = (" --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
           " --/renderer/activeGpu=0 --/renderer/multiGpu/enabled=false"
           " --/app/extensions/registryEnabled=false --/plugins/carb.tasking.plugin/threadCount=8")
    with (args.out / "sim.log").open("x") as log:
        process = await asyncio.create_subprocess_exec(
            str(python), "-Bu", str(HERE / "simulator.py"), "--task_name", TASK,
            "--env_cfg_type", "arx_x5", "--num_envs", "5", "--enable_cameras",
            "--device", "cuda:0", "--device_id", "0", "--kit_args", kit,
            "--policy_name", "InternW0_delta", "--port", url.rsplit(":", 1)[-1], "--protocol", "ws",
            "--policy_server_url", url, "--additional_info", info, "--seed", str(cfg["seed"]),
            "--host", "127.0.0.1", "--headless", cwd=suite, env=env, stdout=log, stderr=asyncio.subprocess.STDOUT)
        try:
            if await process.wait() != 0:
                raise RuntimeError(f"RoboDojo failed. See {log.name}")
        finally:
            if process.returncode is None:
                process.terminate()
                await process.wait()


def main():
    from isaaclab.app import AppLauncher

    register = AppLauncher.add_app_launcher_args

    def exact_options(parser):
        # Isaac Lab's initial parse can otherwise consume --device as --device_id.
        parser.allow_abbrev = False
        register(parser)

    AppLauncher.add_app_launcher_args = staticmethod(exact_options)
    try:
        from src.eval_client import main as client
    finally:
        AppLauncher.add_app_launcher_args = staticmethod(register)

    from env.global_configs import ROOT_DIR
    if Path(ROOT_DIR).resolve() != Path.cwd():
        raise RuntimeError("RoboDojo is reading from a different working tree")
    create = client.create_eval_env

    def traced(*args, **kwargs):
        env = create(*args, **kwargs)
        if (env.task_name, env.step_lim, env.eval_batch, env.num_envs, int(env.eval_seed)) != (
                TASK, 800, True, 5, client.args_cli.seed):
            raise ValueError("Unexpected random stacking environment")
        reset = env.reset

        def traced_reset(*a, **kw):
            result = reset(*a, **kw)
            actual = [int(env.current_env_seed_map[i]) for i in range(5)]
            with Path("../batches.jsonl").open("a") as log:
                log.write(json.dumps(actual) + "\n")
            return result

        env.reset = traced_reset
        return env

    client.create_eval_env = traced
    client.main()


if __name__ == "__main__":
    main()
