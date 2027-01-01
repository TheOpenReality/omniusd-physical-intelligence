"""Score one complete set of independently audited runs through score.py."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from audit import FILES
from records import EVIDENCE, HERE, TASK, save_json, sha, stage


def combine(phase, folders, destination):
    cfg = stage(phase)
    chosen = {}
    manifests = set()
    for out in folders:
        record = json.loads((out / "audit.json").read_text())
        arm = record["arm"]
        if arm in chosen or record["sim_errors"] or (
                record["phase"], record["seed"], record["total"], record["checkpoint"]) != (
                phase, cfg["seed"], len(cfg["primary"]), EVIDENCE["checkpoint_sha256"][arm]):
            raise ValueError(f"Duplicate or unmatched run {out}")
        for key, name in FILES.items():
            if sha(out / name) != record[key + "_sha256"]:
                raise ValueError(f"Changed after audit: {out / name}")
        manifests.add(record["layout_sha256"])
        chosen[arm] = (out, record)
    if set(chosen) != set(cfg["arms"]) or len(manifests) != 1:
        raise ValueError(f"Require {cfg['arms']} on the same {phase} layouts")
    destination.mkdir(parents=True)
    for arm, (out, record) in chosen.items():
        target = destination / arm / TASK
        target.mkdir(parents=True)
        meta = dict(tag=arm, task=TASK, seed=cfg["seed"], count=record["total"],
                    sha256=record["checkpoint"], source="independent_retest",
                    layout_source=record["layout_source"], layout_sha256=record["layout_sha256"])
        save_json(target / "run.json", meta)
        (target / "official.json").write_bytes((out / FILES["native"]).read_bytes())
    subprocess.run([sys.executable, "-B", str(HERE / "score.py"), phase, str(destination)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("main", "repeat"))
    parser.add_argument("destination", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    combine(args.phase, args.runs, args.destination)
