"""Audit the recovery receipts independently of the original 130 formal outcomes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "evaluation/robodojo/internw0_delta"
RESULTS = ROOT / "results/internw0_delta"


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-result", type=Path, help="Native _result.json from the documented P development rerun")
    parser.add_argument("--fixtures", type=Path, help="Original recovery directory holding A/, B/ and C/ fixture logs")
    args = parser.parse_args()

    weights = load(EVAL / "evidence.json")["checkpoint_sha256"]
    protocol = load(EVAL / "protocol.json")
    inputs = {k: v["sha256"] for k, v in load(ROOT / "configs/iw_inputs.json").items()}
    if (sha(ROOT / "configs/iw_inputs.json") != "61488a828bea3198038095edf09e82b619cd5e2526343ae8ffe1b65af5dd8457"
            or inputs["robodojo.json"] != protocol["stats_sha256"]
            or inputs["checkpoints/robodojo.pt"] != weights["P"]):
        raise ValueError("Input manifest differs from the deployment protocol")
    if (sha(RESULTS / "recovery.json") != "c21baf41c02d4fbcc2489afdd800677016217037d8805c0bf5921be0d5dcd2a3"
            or sha(RESULTS / "development.csv") != "75dcf16779e465a11d6f38580ef953dd620cdc9b24397a7b18d7a4672d8b27c1"):
        raise ValueError("Recovery receipts changed")
    data = load(RESULTS / "recovery.json")
    if data["closed_loop"] is not False or set(data["models"]) != set("ABC"):
        raise ValueError("Expected three single-observation runs")
    for arm, model in data["models"].items():
        if (model["sha256"], model["step"], model["tensors"], model["prediction"], model["controls"]) != (
                weights[arm], 3600, sum(protocol["tensor_counts"].values()), [32, 14], [10, 14]):
            raise ValueError(f"Incorrect {arm} receipt")
        if args.fixtures:
            folder = args.fixtures / arm
            if (sha(folder / "policy.jsonl") != model["prediction_log_sha256"]
                    or load(folder / "loaded.json")["sha256"] != weights[arm]
                    or load(folder / "fixture.json")["fixture_sha256"] != data["fixture_sha256"]
                    or load(folder / "history.jsonl")["rgb_sha256"] != data["rgb_sha256"]
                    or load(folder / "policy.jsonl")["seed"] != data["noise_seed"]):
                raise ValueError(f"Observation, weights or predictions changed for {arm}")
    print("  A/B/C: single-frame inference receipts for three step-3600 checkpoints. No success scores.")

    dev = data["dev_P"]
    with (RESULTS / "development.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (dev["checkpoint"] != weights["P"] or dev["seed"] != 2026122423 or dev["total"] != 5
            or [int(r["layout"]) for r in rows] != list(range(5))):
        raise ValueError("Wrong P development set")
    if args.dev_result:
        if sha(args.dev_result) != dev["native_sha256"]:
            raise ValueError("Native development output changed")
        native = load(args.dev_result)["details"]
        for r in rows:
            detail = native[r["layout"]]
            if (str(detail["layout_id"]), str(detail["success"]), detail["score"]) != (
                    r["layout"], r["success"], float(r["score"])):
                raise ValueError("Native development scores differ")
    for column, count in (("success", "successes"), ("archived_success", "archived_successes")):
        if sum(r[column] == "True" for r in rows) != dev[count]:
            raise ValueError("Inconsistent success count")
    if sum(int(r["steps"]) for r in rows) != dev["controls"] or sum(int(r["calls"]) for r in rows) != dev["decisions"]:
        raise ValueError("Incomplete P recovery ledger")
    matches = sum(r["success"] == r["archived_success"] for r in rows)
    print(f'  P: {dev["successes"]}/5 development successes. {matches}/5 outcomes agree with the archive. '
          'Excluded from the main and repeat panels.')


if __name__ == "__main__":
    main()
