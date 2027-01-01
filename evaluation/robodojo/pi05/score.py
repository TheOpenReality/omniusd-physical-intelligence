"""Read a complete General Pickup result or compare two matched native result files."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def outcomes(path):
    result = json.loads(path.read_bytes())
    records = result["details"].values()
    rows = {int(row["layout_id"]): row["success"] for row in records}
    if len(rows) != 50 or len(records) != 50 or result["eval_time"] != 50:
        raise ValueError("Expected 50 distinct scored layouts")
    for row in records:
        if (not 0 <= int(row["layout_id"]) < 55 or type(row["success"]) is not bool
                or "error" in row or float(row["score"]) != int(row["success"])):
            raise ValueError("Unexpected General Pickup record")
    rate = sum(rows.values()) / 50
    if not (math.isclose(result["success_rate"], rate, abs_tol=1e-6)
            and math.isclose(result["score"], 100 * rate, abs_tol=1e-5)):
        raise ValueError("Native totals disagree with per-layout success")
    return rows


def paired_identity(record):
    # Historical receipts may omit the parent. Infer it only for exact archived checkpoints.
    index = Path(__file__).resolve().parents[3] / "results/recipes/adapters.csv"
    with index.open() as stream:
        adapters = {row["run"]: row["sha256"] for row in csv.DictReader(stream)}
    run = record["run"]
    training_seed = int(run.rsplit("_s", 1)[1])
    parent = record.get("parent_sha256")
    if record["checkpoint_sha256"] == adapters[run]:
        if parent and parent != adapters["common"]:
            raise ValueError("Unexpected parent for a historical checkpoint")
        parent = adapters["common"]
    if not parent or len(parent) != 64:
        raise ValueError("A retrained policy must identify its common adapter")
    return training_seed, parent


def receipt(path):
    record = json.loads((path.parent / "pi05_receipt.json").read_text())
    if record["native_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Result file and receipt differ")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--compare", type=Path, help="Matched run with the same evaluation seed")
    args = parser.parse_args()
    rows = outcomes(args.result)
    print(f"{sum(rows.values())}/50 ({sum(rows.values()) / 50:.2%})")
    if args.compare:
        other = outcomes(args.compare)
        a, b = receipt(args.result), receipt(args.compare)
        if paired_identity(a) != paired_identity(b):
            raise ValueError("Training seed or common adapter differs")
        if set(a["layouts"]) != set(map(str, rows)) or set(b["layouts"]) != set(map(str, other)):
            raise ValueError("Receipt is missing scored layout IDs")
        if a["evaluation_seed"] != b["evaluation_seed"] or a["layouts"] != b["layouts"]:
            raise ValueError("Evaluation seed or actual layout digests differ")
        if rows.keys() != other.keys():
            raise ValueError("Scored layout IDs differ. Check replacement layouts.")
        gained = sum(other[k] and not rows[k] for k in rows)
        lost = sum(rows[k] and not other[k] for k in rows)
        print(f"Second run {sum(other.values())}/50, +{gained}/-{lost} by layout ID")


if __name__ == "__main__":
    main()
