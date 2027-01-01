"""Run one seed and split of the independent ACT retest with frozen weights."""
import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np

from retest import ARMS, PANEL, SEEDS, SPLITS, digest, panel, read, weights


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(seed, split, archive, pickup, root, limit):
    plan = panel()
    cases = plan["cases"][split]
    if limit is not None and not 1 <= limit <= len(cases):
        raise ValueError("Invalid smoke run length")
    cases = cases[:limit]
    inventory = pickup / "ycb_inventory.jsonl"
    assets = {r["id"]: r for r in map(json.loads, inventory.read_text().splitlines())}
    sources = {r["name"]: r["sha256"] for r in read(pickup / "ycb/sources.json")["models"]}
    for name, obj in plan["objects"].items():
        path = Path(assets[name]["path"])
        if (sources[name.removeprefix("ycb_")] != obj["archive_sha256"]
                or digest(path) != obj["source_sha256"]
                or digest(path.with_name("texture_map.png")) != obj["texture_sha256"]):
            raise ValueError(f"YCB source, USD or texture mismatch for {name}")

    refs = weights()
    stats = archive / refs[seed, "repeat"]["stats"]
    stats_hash = digest(stats)
    with np.load(stats) as data:
        bound = data["action_mean"].astype(float) + 3. * data["action_std"].astype(float)
        upper = np.minimum(np.pi, bound.reshape(2, 7)[:, 1:3].max(axis=0)).tolist()
    if upper != plan["controller_upper_rad"]:
        raise ValueError("Controller limits differ from the independent retest")
    specs = {}
    for arm in ARMS:
        row = refs[seed, arm]
        path = archive / row["path"]
        if digest(path) != row["sha256"] or stats_hash != row["stats_sha256"]:
            raise ValueError(f"Unexpected {arm} model or normalization")
        specs[arm] = dict(label=arm, sha256=row["sha256"], policy=str(path), operation="policy",
                          seed=1351, stride=20, blend=50., frames=160, steps=1, upper=upper,
                          stems=[r["stem"] for r in cases], step=int(row["step"]),
                          training_seed=seed, split=split)

    root.mkdir(parents=True)
    (root / "plan").mkdir()
    (root / "ledgers").mkdir()
    shutil.copyfile(inventory, root / inventory.name)
    bounds = {name: {k: obj[k] for k in ("asset", "source_sha256", "parts")}
              for name, obj in plan["objects"].items()}
    save(root / "ledgers/ycb_bounds.json", bounds)
    save(root / "ledgers/ycb_initial.json", plan["initial"])
    for row in cases:
        scene = {k: v for k, v in row.items() if k != "stem"}
        np.savez(root / "plan" / f"{row['stem']}.npz", info=json.dumps(scene))
    for arm in ARMS:
        folder = root / "evaluation" / arm
        folder.mkdir(parents=True)
        save(folder / "spec.json", specs[arm])
    files = ("ycb_inventory.jsonl", "ledgers/ycb_bounds.json", "ledgers/ycb_initial.json")
    save(root / "design.json", dict(
        mode="independent_retest", original_results=False, training_seed=seed, split=split,
        cases=cases, full_split=len(cases) == len(plan["cases"][split]), reset_plan_sha256=digest(PANEL),
        controller=dict(upper=upper, units="rad", joints=[2, 3], historical_maxima_available=False,
                        source="min(pi, max_over_arms(action_mean + 3 * action_std))", stats_sha256=stats_hash),
        ledgers={name: digest(root / name) for name in files},
        spec_sha256={arm: digest(root / "evaluation" / arm / "spec.json") for arm in ARMS}))
    print(f"Prepared {seed} {split} · {len(cases)} pairs at {root}")
    return stats.parents[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--archive", type=Path, required=True, help="Directory containing outputs/act_ycb")
    parser.add_argument("--batch", type=Path, required=True, help="Parent of the seed directories")
    parser.add_argument("--limit", type=int, help="Run only the first N layouts for a smoke check")
    parser.add_argument("--prepare-only", action="store_true", help="Check inputs and write plans without a GPU")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Keep Python assertions enabled")
    root = args.batch.resolve() / str(args.seed) / args.split
    policy_root = prepare(args.seed, args.split, args.archive.resolve(), Path(os.environ["ACT_PICKUP"]),
                          root, args.limit)
    if not args.prepare_only:
        os.environ["ACT_RETEST_KIT"] = str(root / "kit")
        from evaluate import record, verify
        for arm in ARMS:
            record(root, arm, policy_root)
        verify(root)
