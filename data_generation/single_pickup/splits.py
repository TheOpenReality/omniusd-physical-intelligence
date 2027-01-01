"""Assign ACT train, development and familiar-pose splits before any policy runs."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

OUT = Path(os.environ["ACT_PICKUP"])


def read(path):
    return json.loads(path.read_text())


def qualified(group):
    records = read(OUT / "plan" / f"{group}_0_0_0.json")
    groups = defaultdict(list)
    for r in records:
        if not r.get("planned"):
            continue
        stem = r["stem"]
        if all(read(OUT / "audit" / f"{stage}_{stem}.json")["passed"]
               for stage in ("raw", "replay", "video")):
            groups[(r["name"], r["side"])].append(r)
    return groups


def ycb_splits(groups):
    """Original target-split-v1 rule, evaluated independently per object and arm."""
    if len(groups) != 8:
        raise ValueError("Need four target objects, each with left and right grasps")
    train, dev, reserve = [], [], []
    for key, rows in sorted(groups.items()):
        ids = [r["stem"] for r in sorted(rows, key=lambda r: r["seed"])]
        if len(ids) < 6:
            raise ValueError(f"Not enough verified grasps for {key}")
        bins = {}
        for row in sorted(rows, key=lambda r: r["seed"]):
            bins.setdefault((row["seed"] % 10) // 2, row["stem"])
        keep = [bins[i] for i in sorted(bins)]
        left = sorted(set(ids) - set(keep),
                      key=lambda s: hashlib.sha256(("target-split-v1-" + s).encode()).hexdigest())
        n = 5 - len(keep)
        train.extend(keep + left[:n])
        dev.append(left[n])
        reserve.extend(left[n+1:])
    return dict(target_train=train, target_dev=dev, target_reserve=reserve)


def omni_split(groups):
    """For fresh runs, cover 30 objects with 50 left and 50 right demonstrations."""
    names = sorted({name for name, _ in groups})
    if len(names) != 30:
        raise ValueError(f"Got {len(names)} objects with qualified grasps. Need exactly 30.")
    selected = []
    for side in (0, 1):
        pairs = []
        for name in names:
            records = groups[name, side]
            if not records:
                raise ValueError(f"No qualified demonstrations for {(name, side)}")
            selected.append(records[0]["stem"])
            if len(records) > 1:
                pairs.append(records[1]["stem"])
        if len(pairs) < 20:
            raise ValueError(f"Need a second verified grasp on 20 objects for arm {side}")
        selected.extend(pairs[:20])
    return selected


if __name__ == "__main__":
    splits = ycb_splits(qualified("target"))
    splits["selected"] = omni_split(qualified("omni"))
    for name, ids in splits.items():
        with (OUT / f"{name}.json").open("x") as stream:
            json.dump(ids, stream, indent=2)
        print(name, len(ids))
