"""Run one local ARX X5 General Pickup seed via the official RoboDojo simulator."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid

from client import verify
from score import outcomes, paired_identity

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from sim_device import simulator_gpu

ROOT = HERE.parents[2]
RUNS = json.loads((ROOT / "results/recipes/orders.json").read_text())["runs"]


async def evaluate(args):
    work = Path(os.environ["THEOMNIUSD_WORKDIR"])
    suite = Path(os.getenv("ROBODOJO_ROOT", work / "RoboDojo")).resolve()
    simulator = Path(os.getenv("SIMPY", work / "simenv/bin/python"))
    verify(suite)
    sim_gpu = simulator_gpu(args.device)
    sys.path.insert(0, str(ROOT / "policies/pi05"))
    sys.path.extend((str(suite), str(suite / "XPolicyLab")))
    import torch
    from safetensors import safe_open
    from policy import BASE_SHA, SETTINGS, Policy, sha
    from adapter import Adapter
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    run = args.run
    checkpoint = args.checkpoint or work / "outputs/pi05" / run / "iter_02000.safetensors"
    fingerprint = sha(checkpoint)
    historical = fingerprint == RUNS[run]["checkpoint_sha256"]
    with safe_open(str(checkpoint), framework="pt") as file:
        metadata = file.metadata()
    details = json.loads(metadata["metadata"])
    if json.loads(metadata["settings"]) != SETTINGS or (details["base"], details["step"]) != (BASE_SHA, 2000):
        raise ValueError("Expected the final continuation adapter for the pinned base")
    if not historical and (details.get("train"), details.get("order_sha256")) != (
        run, RUNS[run]["order_sha256"]
    ):
        raise ValueError("Checkpoint belongs to a different recipe")
    _, parent = paired_identity(dict(run=run, checkpoint_sha256=fingerprint,
                                     parent_sha256=details.get("parent_sha256")))
    torch.manual_seed(args.seed)
    model = Policy(work)
    model.load(checkpoint)
    server = PolicyServer(Adapter(model, args.seed), PolicyServerConfig(host="127.0.0.1", port=0))
    await server.start()
    try:
        run_id = uuid.uuid4().hex
        info = f"ckpt_name={run},action_type=joint"
        native = (suite / "eval_result/RoboDojo/general_pickup/Pi_05/arx_x5" /
                  f"{args.seed}_{info}" / run_id / "_result.json")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=sim_gpu, EVAL_NUM="50", ROBODOJO_RUN_ID=run_id,
                   PYTHONPATH=f"{suite}:{suite / 'XPolicyLab'}",
                   PATH=f"{simulator.parent}:{os.environ['PATH']}",
                   PXR_WORK_THREAD_LIMIT="8", PYTHONDONTWRITEBYTECODE="1")
        kit = (" --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
               " --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=8")
        port = server.url.rsplit(":", 1)[-1]
        process = await asyncio.create_subprocess_exec(
            str(simulator), "-Bu", str(HERE / "client.py"), "--task_name", "general_pickup",
            "--env_cfg_type", "arx_x5", "--num_envs", "10", "--enable_cameras",
            "--device", "cuda:0", "--kit_args", kit, "--device_id", "0",
            "--policy_name", "Pi_05", "--port", port, "--protocol", "ws",
            "--policy_server_url", server.url, "--additional_info", info, "--seed", str(args.seed),
            "--host", "127.0.0.1", "--headless", cwd=suite, env=env)
        if await process.wait() != 0:
            raise RuntimeError(f"RoboDojo client failed on run {run_id}")
    finally:
        await server.stop()
    rows = outcomes(native)
    layouts = suite / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(args.seed)
    record = dict(run=run, evaluation_seed=args.seed, checkpoint_sha256=fingerprint,
                  parent_sha256=parent,
                  historical_weights=historical, successes=sum(rows.values()), episodes=len(rows),
                  native_sha256=sha(native), run_id=run_id,
                  layouts={i: hashlib.sha256((layouts / f"general_pickup_{i}.json").read_bytes()).hexdigest()
                           for i in rows})
    (native.parent / "pi05_receipt.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{run} seed {args.seed}, {sum(rows.values())}/{len(rows)} successes. {native}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True, help="Evaluation seed")
    parser.add_argument("--checkpoint", type=Path, help="Final LoRA. Checked against run identity.")
    parser.add_argument("--device", type=int, default=0, help="Visible CUDA device index for the RoboDojo client")
    asyncio.run(evaluate(parser.parse_args()))
