"""Reconcile native results, layout order, observations, action chunks and paired noise."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from layouts import LAYOUTS
from records import EVIDENCE, INSTRUCTION, PROTOCOL, TASK, noise, paired, read_archive, save_json, sha, stage

FILES = {"native": "native/_result.json", "policy": "policy/policy.jsonl",
         "history": "policy/history.jsonl", "load": "policy/loaded.json",
         "layout": "layout_check.json", "batches": "batches.jsonl", "sim": "sim.log"}


def traces(out, cfg):
    history = {i: [] for i in cfg["primary"]}
    calls = {i: [] for i in cfg["primary"]}
    with (out / FILES["history"]).open() as stream:
        for line in stream:
            obs = json.loads(line)
            idx = cfg["reset_ids"].index(obs["reset"]) * 5 + obs["slot"]
            if not 0 <= obs["slot"] < 5 or obs["tick"] != len(history[idx]):
                raise ValueError(f"Observation order at layout {idx}")
            if len(obs["state"]) != 14 or not all(map(math.isfinite, obs["state"])):
                raise ValueError(f"Invalid state at layout {idx}")
            history[idx].append(obs)

    with (out / FILES["policy"]).open() as stream:
        for line in stream:
            row = json.loads(line)
            reset, slot, call = map(int, row["key"].split("_"))
            idx = cfg["reset_ids"].index(reset) * 5 + slot
            tick = 10 * call
            if not 0 <= slot < 5 or call != len(calls[idx]) or (
                    row["env"], row["task"], row["call"], row["tick"], row["seed"]) != (
                    slot, INSTRUCTION, call, tick, noise(cfg["seed"], reset, slot, call)):
                raise ValueError(f"Unexpected policy decision {row['key']}")
            chunk = np.asarray(row["chunk"])
            if chunk.shape != (32, 14) or not np.isfinite(chunk).all():
                raise ValueError(f"Invalid prediction {row['key']}")
            obs = history[idx][tick]
            if row["state"] != obs["state"] or row["rgb_saved"] != (call % 20 == 0):
                raise ValueError(f"Observation mismatch {row['key']}")
            if row["rgb_saved"]:
                rgb = np.load(out / "policy/frames" / f"{reset}_{slot}_{call}.npy")
                if (rgb.dtype != np.uint8 or rgb.shape != (3, 480, 640, 3)
                        or hashlib.sha256(rgb).hexdigest() != obs["rgb_sha256"]):
                    raise ValueError(f"Camera frame mismatch {row['key']}")
            calls[idx].append(call)
    for i, records in history.items():
        if not 0 < len(records) <= 800 or len(calls[i]) != (len(records) + 9) // 10:
            raise ValueError(f"Invalid control or decision count at layout {i}")
    return history, calls


def summarize(out, cfg):
    native = json.loads((out / FILES["native"]).read_text())
    if native["eval_time"] != len(cfg["primary"]) or set(native["details"]) != set(map(str, cfg["primary"])):
        raise ValueError("Incomplete native layout set")
    history, calls = traces(out, cfg)
    summary = []
    for idx in cfg["primary"]:
        sim = native["details"][str(idx)]
        if sim["layout_id"] != idx or "error" in sim or type(sim["success"]) is not bool:
            raise ValueError(f"Invalid native result at layout {idx}")
        summary.append(dict(layout_id=idx, success=sim["success"], score=sim["score"],
                            steps=len(history[idx]), calls=len(calls[idx]),
                            first_rgb=history[idx][0]["rgb_sha256"]))
    successes = sum(r["success"] for r in summary)
    if not math.isclose(successes / len(summary), native["success_rate"], abs_tol=1e-6):
        raise ValueError("Incorrect native success count")
    return successes, summary


def audit(out, archive=None):
    scene = json.loads((out / FILES["layout"]).read_text())
    phase = scene["phase"]
    cfg = stage(phase)
    seed = cfg["seed"]
    loaded = json.loads((out / FILES["load"]).read_text())
    arm = loaded["variant"]
    counts = {k: n for k, n in PROTOCOL["tensor_counts"].items() if n}
    if arm not in cfg["arms"] or scene["seed"] != seed or (
            loaded["mode"], loaded["task"], loaded["sha256"], loaded["seed"], loaded["tensor_counts"],
            loaded["stats_sha256"], loaded["yaml_sha256"], loaded["step"]) != (
            "run", TASK, EVIDENCE["checkpoint_sha256"][arm], seed, counts,
            PROTOCOL["stats_sha256"], PROTOCOL["xpl"]["config/eval_model.yaml"], 9090 if arm == "P" else 3600):
        raise ValueError("Unexpected policy or evaluation seed")
    batches = [json.loads(line) for line in (out / FILES["batches"]).read_text().splitlines()]
    if batches != [cfg["primary"][i:i + 5] for i in range(0, len(cfg["primary"]), 5)]:
        raise ValueError("Simulator changed the layout order")
    directory = out / "dojo" / LAYOUTS / str(seed)
    if [sha(directory / f"{TASK}_{i}.json") for i in cfg["primary"]] != scene["layouts"]:
        raise ValueError("Layout changed during simulation")
    successes, summary = summarize(out, cfg)
    if scene["source"] == "archive":
        if not archive:
            raise ValueError("Rechecking archived layouts requires --archive")
        with read_archive(archive) as z:
            rows = paired(z, phase)
        for new, old, digest in zip(summary, rows, scene["layouts"], strict=True):
            if digest != old["layout_sha256"]:
                raise ValueError("Layout differs from the archived comparison")
            new.update(archived_success=old[f"{arm}_success"].lower() == "true",
                       archived_steps=int(old[f"{arm}_steps"]), archived_calls=int(old[f"{arm}_calls"]),
                       archived_score=float(old[f"{arm}_score"]), first_rgb_equal=new["first_rgb"] == old[f"{arm}_first_rgb"])
    elif scene["source"] != "local" or archive:
        raise ValueError("Use --archive only on runs prepared from the original archive")
    errors = [line[:300] for line in (out / "sim.log").read_text(errors="replace").splitlines() if "[Error]" in line]
    report = dict(protocol="independent reconstruction", phase=phase, arm=arm, seed=seed,
                  checkpoint=loaded["sha256"], layout_source=scene["source"],
                  successes=successes, total=len(summary), sim_errors=errors, layouts=summary,
                  controls=sum(r["steps"] for r in summary), decisions=sum(r["calls"] for r in summary))
    report.update({key + "_sha256": sha(out / name) for key, name in FILES.items()})
    destination = out / "audit.json"
    if destination.exists():
        if json.loads(destination.read_text()) != report:
            raise ValueError("Existing audit differs from reconstructed records")
    else:
        save_json(destination, report)
    print(f"{phase} {arm} {successes}/{len(summary)} on {scene['source']} layouts")
    if errors:
        raise ValueError("Inspect simulator errors before scoring")
    return report


def compare_videos(out, report):
    import cv2

    comparisons = []
    for row in report["layouts"]:
        status = "success" if row["success"] else "fail"
        lengths = []
        for camera in ("head", "left_wrist", "right_wrist"):
            video = out / "native" / f"episode_{row['layout_id']:07d}_cam_{camera}_{status}.mp4"
            cap = cv2.VideoCapture(str(video))
            try:
                frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if frames < 1 or not cap.read()[0]:
                    raise ValueError(video)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frames - 1)
                if not cap.read()[0]:
                    raise ValueError(video)
            finally:
                cap.release()
            lengths.append(frames)
        if len(set(lengths)) != 1:
            raise ValueError("Camera frame counts differ")
        comparisons.append(dict(row, frames_per_video=lengths[0]))
    with (out / "comparison.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=comparisons[0])
        writer.writeheader()
        writer.writerows(comparisons)
    print(f"Checked {3 * len(comparisons)} videos")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--videos", action="store_true")
    args = parser.parse_args()
    report = audit(args.run, args.archive)
    if args.videos:
        compare_videos(args.run, report)
