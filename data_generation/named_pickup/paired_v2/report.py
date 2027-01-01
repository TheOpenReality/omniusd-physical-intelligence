"""Persist attempt-level decisions, and seal only a fully read back paired dataset."""
import json
import os
import sys
from pathlib import Path
from prepare import digest, freeze


def read(p):
    return json.loads(p.read_text())


def ready(d, sid):
    path = d / "scenes" / sid / "physics.json"
    return path.exists() and not (d / "tries" / read(path)["run"] / "result.json").exists()


def collect_results(d, keys):
    tries = {}
    for folder in sorted((d / "tries").iterdir()):
        path = folder / "result.json"
        if not path.is_file():
            path = folder / "progress.json"
        if not path.is_file():
            continue
        item = read(path)
        failures = {k: v["reasons"] for k, v in {**item.get("checks", {}), **item.get("video", {})}.items()
                    if v.get("reasons")}
        tries.setdefault((item["scene"], item["attempt"]), []).append(dict(
            run=folder.name, status=item["outcome"], reasons=failures, recipe=item["recipe_sha256"]))
    tmp = d / "seed_ledger.part"
    with tmp.open("w") as stream:
        for p in sorted((d / "candidates").glob("*.json")):
            log = read(p)
            sid = log["scene"]
            assert sid in keys and log["plan_sha256"] == os.environ["EXP_PLAN_SHA256"]
            for trial in log["trials"]:
                row = dict(scene=sid, seed=trial["layout_seed"], rejected=trial.get("reject"),
                           candidate_log=p.name, plans=trial["plans"])
                for plan in row["plans"]:
                    plan["executions"] = tries.get((sid, plan["attempt"]), [])
                    assert all(x["recipe"] == plan["sha256"] for x in plan["executions"])
                print(json.dumps(row), file=stream)
    tmp.replace(d / "seed_ledger.jsonl")


def main():
    d = Path(os.environ["PI"]) / "named9000"
    run = read(d / "run.json")
    keys = [f"S{i:03d}" for i in run["tables"]]
    mode = sys.argv[1]
    if mode == "resume":
        pending = [f"S{int(i):03d}" for i in os.environ["NAMED_TABLES"].split(",")]
        if not all(ready(d, sid) for sid in pending):
            return 3
        return 0
    if mode == "pending":
        return 0 if any(ready(d, sid) for sid in keys) else 3
    collect_results(d, keys)
    passed = {k for k in keys if (d / "scenes" / k / "accepted.json").exists()}
    print(f"Passed {len(passed)}/{len(keys)} complete tables")
    if mode == "record":
        open_sessions = [sid for sid in keys if ready(d, sid)]
        if open_sessions:
            raise SystemExit(f"Renderer did not finish tables {open_sessions}. Inspect logs and resume.")
        return 0
    if passed != set(keys):
        raise SystemExit(f"Missing pairs {sorted(set(keys)-passed)}. Inspect seed_ledger.jsonl and logs.")
    if mode == "require":
        return 0
    assert mode == "certify"
    root = d / f"dataset{2*len(keys)}"
    cert = read(root / "reader.json")
    rows = list(map(json.loads, (root / "episodes.jsonl").read_text().splitlines()))
    assert cert["passed"] and cert["episodes"] == len(rows) == 2*len(keys)
    assert cert["receipts_sha256"] == digest(root / "episodes.jsonl")
    assert cert["frames"] == sum(r["length"] for r in rows)
    assert cert["items_read"] == 3*len(rows) and cert["images"] == 9*len(rows)
    assert read(root / "ids.json") == [f"{run['source']}_{k}{s}" for k in keys for s in "AB"]
    assert len({r["action_sha256"] for r in rows}) == len(rows)
    assert digest(d / "plan.json") == os.environ["EXP_PLAN_SHA256"]
    cert.update(plan_sha256=os.environ["EXP_PLAN_SHA256"], source=run["source"], tables=len(keys),
                independent_replays=len(rows), camera_videos=3*len(rows),
                seed_ledger_sha256=digest(d / "seed_ledger.jsonl"))
    freeze(d / "checks/final_passed.json", cert)
    print("Verified", root.resolve(), cert)
    return 0


if __name__ == "__main__":
    sys.exit(main())
