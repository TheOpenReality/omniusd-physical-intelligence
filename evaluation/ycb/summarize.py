"""Combine the three paired ACT seeds without mixing the two test populations."""
import csv
import json
import os
from pathlib import Path

from schedule import ARMS, SEEDS


def summarize(root, split):
    scores = {arm: {} for arm in ARMS}
    layouts = None
    steps = {}
    for seed in SEEDS:
        path = root / str(seed) / split / "episodes.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if row["split"] != split or int(row["training_seed"]) != seed:
                raise ValueError(f"Wrong split or seed in {path}")
            step = int(row["step"])
            if steps.setdefault(seed, step) != step:
                raise ValueError(f"Mismatched checkpoint steps in {path}")
            key = (seed, row["stem"], row["asset"], row["seed"])
            side = scores[row["arm"]]
            if key in side or row["passed"] not in ("0", "1"):
                raise ValueError(f"Invalid binary or duplicate result in {path}")
            side[key] = int(row["passed"])
        for data in scores.values():
            keys = {k[1:] for k in data if k[0] == seed}
            if layouts is None:
                layouts = keys
            if not keys or keys != layouts:
                raise ValueError(f"Incomplete pairing in {path}")
    if split == "test" and len(layouts) != 80:
        raise ValueError("The unseen split requires all 80 cases")
    return dict(split=split, steps=steps, layouts=len(layouts),
                trials_per_arm=len(layouts) * len(SEEDS),
                successes={arm: sum(rows.values()) for arm, rows in scores.items()})


if __name__ == "__main__":
    root = Path(os.environ["AO"]) / "evaluation"
    for split in ("test", "reserve"):
        print(json.dumps(summarize(root, split)))
