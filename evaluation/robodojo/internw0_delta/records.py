"""Portable identifiers and the paired diffusion schedule for X5 bowl stacking."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from score import HERE, ROUNDS

TASK = "stack_bowls_random"
INSTRUCTION = "Stack the three bowls together."
PHASES = {"dev": (2026122423, 5, "PAC", "eval", "dev"), **ROUNDS}
EVIDENCE = json.loads((HERE / "evidence.json").read_text())
PROTOCOL = json.loads((HERE / "protocol.json").read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def stage(phase):
    seed, n, arms, _, _ = PHASES[phase]
    return dict(seed=seed, primary=list(range(n)), reset_ids=list(range(2, n // 5 * 2 + 1, 2)),
                arms=arms)


def noise(seed, reset, slot, call):
    # Slot is the original position in each reset, even after other scenes finish.
    fields = dict(base_seed=2609, task=TASK, eval_seed=str(seed),
                  diagnostic_noise=91107, reset=reset, env_idx=slot, call=call)
    data = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big") >> 1


def check_files(files):
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")


def resolve(args):
    root = args.root
    assets = args.assets or root / "assets"
    weights = args.weights or root / "checkpoints"
    checkpoint = args.checkpoint or weights / ("robodojo.pt" if args.arm == "P" else f"{args.arm}/final.pt")
    stats = args.stats or root / "robodojo.json"
    xpl = args.dojo / "XPolicyLab/policy/InternW0_delta"
    check_files({xpl / k: v for k, v in PROTOCOL["xpl"].items()})
    check_files({checkpoint: EVIDENCE["checkpoint_sha256"][args.arm], stats: PROTOCOL["stats_sha256"]})
    inputs = json.loads((HERE.parents[2] / "configs/iw_inputs.json").read_text())
    check_files({assets / k.removeprefix("assets/"): v["sha256"]
                 for k, v in inputs.items() if k.startswith("assets/")})
    return dict(checkpoint_path=str(checkpoint.resolve()), dataset_stats_path=str(stats.resolve()),
                base_model_dir=str((assets / "Wan-AI/Wan2.2-TI2V-5B").resolve()),
                vlm_model_path=str((assets / "Alibaba-DAMO-Academy/RynnBrain1.1-2B").resolve()),
                train_config_path=str(xpl / "config/eval_model.yaml"))


def read_archive(path):
    check_files({path: EVIDENCE["IW-full-final.zip"]})
    return ZipFile(path)


def paired(z, phase):
    seed, n, arms, root, name = PHASES[phase]
    archived = json.loads(z.read(f"{root}/runs/{name}/stage.json"))
    cfg = stage(phase)
    if any(archived[k] != cfg[k] for k in ("seed", "primary", "reset_ids")) or set(archived["groups"]) != set(arms):
        raise ValueError(f"Unexpected {phase} protocol")
    raw = z.read(f"{root}/review/{name}/paired.csv").decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(raw)))
    if [int(r["layout_id"]) for r in rows] != list(range(n)):
        raise ValueError(f"Incomplete {phase} table")
    for i, row in enumerate(rows):
        reset, slot = cfg["reset_ids"][i // 5], i % 5
        if noise(seed, reset, slot, 0) != int(row["noise_seed"]):
            raise ValueError((phase, i))
    return rows


def verify(archive):
    seeds = [noise(cfg["seed"], reset, slot, 0) for cfg in map(stage, PHASES)
             for reset in cfg["reset_ids"] for slot in range(5)]
    if hashlib.sha256(json.dumps(seeds).encode()).hexdigest() != PROTOCOL["initial_seeds_sha256"]:
        raise ValueError("Incorrect paired noise schedule")
    print(f"Verified {len(seeds)} initial diffusion seeds. No inference.")
    if not archive:
        return

    import numpy as np

    with read_archive(archive) as z:
        for phase in PHASES:
            paired(z, phase)
        cfg = stage("main")
        for arm, digest in EVIDENCE["checkpoint_sha256"].items():
            with np.load(io.BytesIO(z.read(f"night/static_replay/{arm}.npz"))) as saved:
                delta = float(np.abs(saved["controls"] - saved["expected"]).max())
                if str(saved["sha"]) != digest or not delta < 1e-4:
                    raise ValueError(f"Historical prediction mismatch in {arm}")
                for layout, tick, seed in zip(saved["layout"], saved["tick"], saved["seeds"], strict=True):
                    reset = cfg["reset_ids"][int(layout) // 5]
                    if noise(cfg["seed"], reset, int(layout) % 5, int(tick) // 10) != seed:
                        raise ValueError((arm, layout, tick))
                print(arm, len(saved["seeds"]), "archived probes, max absolute error", delta)
