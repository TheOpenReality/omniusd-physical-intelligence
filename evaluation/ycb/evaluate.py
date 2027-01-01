"""Evaluate one development-selected ACT pair on matched initial states."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

from schedule import ARMS, SEEDS, CANDIDATES

AO = Path(os.environ["AO"])
SOURCE = Path(os.environ["ACT_PICKUP"])
SCENE_KEYS = ("seed", "color", "sky", "key", "rot", "apertures", "focal_lengths",
              "head", "wrist", "material", "offset", "uv_scale", "power", "isolated_asset")


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(seed, split, root):
    run = AO / "runs" / str(seed)
    selected = load(run / "selected.json")
    if not selected["passed"] or selected["step"] not in CANDIDATES:
        raise ValueError("Use a jointly selected ACT checkpoint pair")
    with np.load(AO / "data/train.npz") as d:
        actions = d["action"].reshape(-1, 2, 7)
        assert len(d["lengths"]) == 40 and np.all(actions[:, :, 1:3].min((0, 1)) == 0.)
        upper = actions[:, :, 1:3].max((0, 1)).tolist()
    if split == "test":
        stems = [r["stem"] for r in load(SOURCE / "plan/test_0_0_0.json")]
        assert len(stems) == 80
    else:
        stems = load(SOURCE / "target_reserve.json")
        assert set(stems).isdisjoint(r["stem"] for r in load(SOURCE / "plan/test_0_0_0.json"))
    assert stems and len(stems) == len(set(stems))
    for partition in ("target_train", "target_dev", "selected"):
        assert set(stems).isdisjoint(load(SOURCE / f"{partition}.json"))

    root.mkdir(parents=True, exist_ok=False)
    for name in ("plan", "ledgers", "evaluation"):
        (root / name).mkdir()
    for name in ("ycb_inventory.jsonl", "ledgers/ycb_bounds.json", "ledgers/ycb_initial.json"):
        (root / name).symlink_to((SOURCE / name).resolve(strict=True))
    # Only initial poses enter the simulator. The service receives RGB and proprioception.
    for stem in stems:
        with np.load(SOURCE / "plan" / f"{stem}.npz") as f:
            info = json.loads(str(f["info"]))
        scene = {k: info[k] for k in ("name", "xy", "angle", "side", "seed", "awake")}
        np.savez(root / "plan" / f"{stem}.npz", info=json.dumps(scene))
    for arm in ARMS:
        path = run / arm / "selected.safetensors"
        sha = digest(path)
        assert selected["arms"][arm]["sha256"] == sha
        directory = root / "evaluation" / arm
        directory.mkdir()
        spec = dict(label=arm, sha256=sha, policy=str(path), operation="policy", seed=1351,
                    stride=20, blend=50., frames=160, steps=1, upper=upper, stems=stems,
                    step=selected["step"], training_seed=seed, split=split)
        (directory / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")


def record(root, arm, policy_root=AO):
    spec = load(root / "evaluation" / arm / "spec.json")
    script = Path(os.environ["AC"]) / "serve_act.py"
    with tempfile.TemporaryDirectory() as ipc, (root / f"{arm}.policy.log").open("x") as log:
        address = Path(ipc) / "act.sock"
        request = root / f"{arm}.request.json"
        request.write_text(json.dumps(dict(spec, socket=str(address))))
        service = subprocess.Popen([sys.executable, "-B", str(script), str(address), spec["policy"]],
                                   env=dict(os.environ, AO=str(policy_root)), stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(1200):
                if service.poll() is not None:
                    raise RuntimeError(f"ACT service stopped ({service.returncode})")
                if address.is_socket():
                    break
                time.sleep(.1)
            else:
                raise TimeoutError("ACT service failed to start")
            command = 'source "$AC/env.sh"; export OUT="$ACT_STAGE"; run_isaac "$ACT_COLLECT/execute.py" policy'
            subprocess.run(["bash", "-ec", command], check=True,
                           env=dict(os.environ, ACT_STAGE=str(root), ACT_REQUEST=str(request),
                                    PICKUP_EVAL_GPU="0"))
            # A Kit shutdown can return status zero after an incomplete rollout.
            for stem in spec["stems"]:
                trace = root / "evaluation" / arm / f"{stem}.npz"
                if not trace.is_file():
                    raise RuntimeError(f"Isaac Sim did not save {trace}. Check its output and {arm}.policy.log.")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.connect(str(address))
                client.sendall(struct.pack("!i", -1))
            if service.wait(timeout=30):
                raise RuntimeError(f"Check {arm}.policy.log")
        finally:
            if service.poll() is None:
                service.terminate()
                service.wait()


def verify(root):
    os.environ["OUT"] = str(root)
    from score import verify_trace

    rows, initial = [], {}
    for arm in ARMS:
        directory = root / "evaluation" / arm
        spec = load(directory / "spec.json")
        for stem in spec["stems"]:
            trace, _, row = verify_trace(directory, spec, stem)
            scene = json.loads(str(trace["scene"]))
            attrs = {k: scene[k] for k in SCENE_KEYS}
            start = {k: trace[k][0] for k in ("item", "qpos", "links", "state")}
            ref, other = initial.setdefault(stem, (attrs, start))
            assert ref == attrs
            for key in start:
                np.testing.assert_allclose(start[key], other[key], rtol=0, atol=1.e-4)
            rows.append(row)
    with (root / "episodes.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for arm in ARMS:
        results = [r["passed"] for r in rows if r["arm"] == arm]
        print(arm, sum(results), "/", len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("split", choices=("test", "reserve"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Evaluation requires Python assertions")
    root = AO / "evaluation" / str(args.seed) / args.split
    if not args.verify_only:
        prepare(args.seed, args.split, root)
        for arm in ARMS:
            record(root, arm)
    verify(root)
