"""Build an isolated, reproducible X5 collection run from the frozen v1 roster."""
import hashlib
import json
import os
import sys
from pathlib import Path


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze(p, obj):
    blob = (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if p.exists():
        if p.read_bytes() != blob:
            raise ValueError(f"Run input differs: {p}. Choose another run directory.")
        return
    tmp = p.with_suffix(".part")
    tmp.write_bytes(blob)
    tmp.replace(p)


def prepare(root, source, seed, first, count):
    if not (0 < seed < 2**32 and 1 <= count <= 500 and 1 <= first <= 4501 - count):
        raise ValueError("Use a positive 32-bit seed and 1 to 500 contiguous tables within 1..4500")
    if root == source.parent or (root / "named9000").resolve() == source:
        raise ValueError("Use a new output directory, separate from the original collection")
    expected = root / f"x5v2_{seed}"
    link = root / "named9000"
    if not link.is_symlink() and link.exists():
        raise ValueError(f"Cannot reuse an existing collection directory {link}")
    if link.is_symlink() and link.resolve() != expected:
        raise ValueError(f"Run root is already used by another batch {root}")
    if expected.is_symlink() or (expected.exists() and not (expected / "run.json").exists()):
        raise ValueError(f"Unrecognized batch {expected}")
    plan = json.loads((source / "plan.json").read_text())
    checks = source / "checks"
    review = json.loads((checks / "prompt_review.json").read_text())
    groups = json.loads((checks / "groups.json").read_text())
    bank = json.loads((checks / "grasp_bank.json").read_text())
    assets = {r["asset"]: r for r in json.loads((checks / "assets.json").read_text())}
    old_hash = digest(source / "plan.json")
    if review["plan_sha256"] != old_hash:
        raise ValueError("Review does not match the roster")
    inventory = Path(os.environ["OUT"]) / "inventory.jsonl"
    objects = {x["id"]: x for x in map(json.loads, inventory.read_text().splitlines())}
    tables = list(range(first, first + count))
    relevant = set()
    # Reuse reviewed language and object rosters only. New seeds, geometry and actions.
    for i in tables:
        scene = plan["scenes"][i - 1]
        names = scene["objects"]
        if (scene["scene"] != f"S{i:03d}" or len(names) != 10
                or len({groups[a] for a in names}) != 10):
            raise ValueError(f"Ambiguous or invalid roster {i}")
        pair = plan["episodes"][2*i - 2:2*i]
        if scene["targets"] != [e["asset_id"] for e in pair] or len(set(scene["targets"])) != 2:
            raise ValueError(f"Inconsistent targets at table {i}")
        for letter, e in zip("AB", pair, strict=True):
            a = e["asset_id"]
            if (a not in names or e["episode"] != scene["scene"] + letter
                    or e["prompt_draft"] != review["accepted_instructions"][a]
                    or e["arm_plan"] not in ("left", "right")
                    or not bank[a][str(int(e["arm_plan"] == "right"))]):
                raise ValueError(f"Invalid target {a} on table {i}")
        relevant.update(names)
        # Keep the seed unique across table IDs, even when farms split the same roster.
        scene["sequence_seed"] = (seed << 16) | i
    usd = Path(os.environ["USDROOT"])
    for name in sorted(relevant):
        meta = assets[name]
        path = usd / meta["file"]
        if (objects[name]["path"] != meta["file"] or digest(path) != meta["sha256"]
                or digest(path.parent / "runnables/physics/physx.usda") != meta["physics_sha256"]):
            raise ValueError(f"Different simulation asset {name}")
    run = dict(schema="x5-paired-v2", source=expected.name, seed=seed, tables=tables,
               roster_sha256=old_hash, inventory_sha256=digest(inventory),
               inputs={name: digest(checks / name) for name in
                       ("grasp_bank.json", "prompt_review.json", "groups.json", "assets.json")})
    from dojo_appearance import profile
    style = profile(os.environ.get("X5_APPEARANCE", "legacy"))
    if style is not None:
        run["appearance"] = style
    expected.mkdir(parents=True, exist_ok=True)
    freeze(expected / "run.json", run)
    if not link.is_symlink():
        link.symlink_to(expected.name, target_is_directory=True)
    for d in ("plans", "checks", "scenes", "tries", "logs", "ingest", "candidates"):
        (expected / d).mkdir(exist_ok=True)
    # Upstream modules validate the complete 4,500-roster template. Only run.tables is scheduled.
    plan["paired_v2"] = run
    freeze(expected / "plan.json", plan)
    new_hash = digest(expected / "plan.json")
    freeze(expected / "checks/grasp_bank.json", bank)
    freeze(expected / "checks/distribution.json", dict(plan_sha256=new_hash, tables=tables))
    freeze(expected / "checks/prompt_review.json", dict(review, plan_sha256=new_hash))
    print(new_hash)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), *map(int, sys.argv[3:]))
