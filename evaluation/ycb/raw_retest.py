"""Audit a complete ACT retest from local traces, then compare or export paired records."""
import argparse
from itertools import permutations
import json
import os
from pathlib import Path
import sys

import numpy as np

from retest import (ARMS, EVIDENCE, ROOT, SEEDS, SPLITS, digest, display, panel, read,
                    render, summarize, table, weights)

sys.path[:0] = [str(ROOT / "common/pickup"), str(ROOT / "common/x5")]


def first_rgb(a, b):
    # Mean absolute channel error, averaged equally over the three cameras.
    distances = np.array([[np.abs(x.astype(np.int16) - y).mean() for y in b] for x in a])
    actual = distances.diagonal().mean()
    alternative = min(distances[[0, 1, 2], order].mean() for order in permutations(range(3))
                      if order != (0, 1, 2))
    return f"{actual:.9f}", f"{alternative-actual:.9f}"


def check_panel(root, seed, split, plan, refs):
    os.environ["OUT"] = str(root)
    import score
    import silhouette
    score.OUT = silhouette.OUT = root
    design = read(root / "design.json")
    cases = plan["cases"][split]
    stems = [r["stem"] for r in cases]
    upper = plan["controller_upper_rad"]
    if (design["mode"] != "independent_retest" or design["original_results"] or not design["full_split"]
            or design["cases"] != cases or design["training_seed"] != seed or design["split"] != split
            or design["controller"]["upper"] != upper):
        raise ValueError(f"Unexpected design in {root}")
    for name in ("ycb_inventory.jsonl", "ledgers/ycb_bounds.json", "ledgers/ycb_initial.json"):
        if digest(root / name) != design["ledgers"][name]:
            raise ValueError(f"Changed {root / name}")
    initial = read(root / "ledgers/ycb_initial.json")
    bounds = read(root / "ledgers/ycb_bounds.json")
    if (any(initial[s] != plan["initial"][s] for s in stems) or
            any(bounds[name][k] != obj[k] for name, obj in plan["objects"].items()
                for k in ("asset", "parts", "source_sha256"))):
        raise ValueError(f"Changed camera references in {root}")
    rows = table(root / "episodes.csv")
    saved = {(r["arm"], r["stem"]): r for r in rows}
    if len(saved) != len(rows) or set(saved) != {(a, s) for a in ARMS for s in stems}:
        raise ValueError(f"Incomplete ledger in {root}")
    jobs = {}
    for arm in ARMS:
        folder = root / "evaluation" / arm
        spec = read(folder / "spec.json")
        req = read(root / f"{arm}.request.json")
        weight = refs[seed, arm]
        expected = dict(operation="policy", training_seed=seed, split=split, label=arm,
                        step=int(weight["step"]), sha256=weight["sha256"], stems=stems,
                        seed=1351, stride=20, blend=50., frames=160, steps=1, upper=upper)
        if (digest(folder / "spec.json") != design["spec_sha256"][arm]
                or any(spec[k] != v for k, v in expected.items())
                or {k:v for k, v in req.items() if k != "socket"} != spec
                or f"READY {weight['sha256']}" not in (root / f"{arm}.policy.log").read_text().splitlines()
                or design["controller"]["stats_sha256"] != weight["stats_sha256"]):
            raise ValueError(f"Weight, request or controller mismatch in {folder}")
        jobs[arm] = folder, spec, req

    for case in cases:
        stem = case["stem"]
        for arm, (folder, spec, req) in jobs.items():
            trace, rgb, row = score.verify_trace(folder, spec, stem)
            meta = json.loads(str(trace["info"]))
            if json.loads(str(trace["request"])) != req or any(
                    meta["layout_side" if k == "side" else k] != v for k, v in case.items() if k != "stem"):
                raise ValueError(f"Unexpected request or layout in {folder}/{stem}")
            if {k: str(v) for k, v in row.items()} != saved[arm, stem]:
                raise ValueError(f"Computed metrics differ from episodes.csv at {folder}/{stem}")
            state = np.concatenate([trace[k][0].ravel() for k in ("item", "qpos", "links", "state")])
            yield case, row, json.loads(str(trace["scene"])), state, rgb


def recover(batch):
    plan, refs = panel(), weights()
    pairs, starts = {}, {}
    for split in SPLITS:
        for seed in SEEDS:
            root = batch / str(seed) / split
            for case, row, scene, state, rgb in check_panel(root, seed, split, plan, refs):
                stem, arm = row["stem"], row["arm"]
                ref, origin = starts.setdefault(stem, (scene, state))
                delta = float(np.max(np.abs(state - origin)))
                if scene != ref or delta > 1e-4:
                    raise ValueError(f"Unmatched initial conditions at {root}/{stem}")
                if arm == "repeat":
                    pair = dict(split=split, seed=seed, stem=stem, asset=case["name"],
                                repeat=row["passed"], repeat_failures=row["reasons"], max_initial_error=delta)
                    first = rgb
                else:
                    mae, margin = first_rgb(first, rgb)
                    pair.update(omni100=row["passed"], omni100_failures=row["reasons"],
                                max_initial_error=max(delta, pair["max_initial_error"]),
                                rgb_mae=mae, order_margin=margin)
                    pairs[split, stem, seed] = pair
            print(seed, split, "verified", flush=True)
    return [pairs[s, r["stem"], seed] for s in SPLITS for r in plan["cases"][s] for seed in SEEDS]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--out", type=Path, help="Write a new result directory instead of comparing with the release")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep physics and integrity assertions enabled")
    rows = recover(args.batch.resolve())
    summaries = summarize(rows)
    if args.out:
        args.out.mkdir(parents=True)
    for filename, records in (("pairs.csv", rows), ("summary.csv", summaries)):
        csv_text = render(records)
        if args.out:
            (args.out / filename).write_text(csv_text)
        elif csv_text != (EVIDENCE / filename).read_text():
            raise ValueError(f"Raw verification differs from {filename}")
    display(rows, summaries)
