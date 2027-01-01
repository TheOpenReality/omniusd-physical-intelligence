"""Check the independent ACT retest using Python 3.11's standard library."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, quantiles

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "results/act/retest"
PANEL = EVIDENCE / "panel.json"
SEEDS = (8121, 8123, 8125)
ARMS = ("repeat", "omni100")
SPLITS = ("test", "supplement")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def render(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def weights():
    return {(int(r["initial_seed"]), {"0": "repeat", "100": "omni100"}[r["condition"]]): r
            for r in table(EVIDENCE.parent / "selected.csv")}


def panel():
    plan = read(PANEL)
    suite = read(ROOT / "data_generation/single_pickup/ycb_suite.json")
    for split, group in zip(SPLITS, ("test", "target")):
        expected = []
        for j, name in enumerate(suite[group]):
            indices = range(20) if split == "test" else range(20, 28 if j < 3 else 27)
            prefix, base = ("test", 100000) if split == "test" else ("new_target", 80000)
            expected.extend((f"{prefix}_{j:02d}_{i:03d}_r0", "ycb_" + name,
                             base + 250*j + i, i % 2) for i in indices)
        cases = plan["cases"][split]
        if [(r["stem"], r["name"], r["seed"], r["side"]) for r in cases] != expected:
            raise ValueError(f"Wrong layout grid for {split}")
        for row in cases:
            if row["name"] != plan["initial"][row["stem"]]["name"] or row["name"] not in plan["objects"]:
                raise ValueError(f"Missing camera reference for {row['stem']}")
    return plan


def summarize(rows):
    cases = panel()["cases"]
    required = {(s, str(seed), case["stem"], case["name"]) for s in SPLITS
                for case in cases[s] for seed in SEEDS}
    actual = {(r["split"], str(r["seed"]), r["stem"], r["asset"]) for r in rows}
    if required != actual or len(rows) != len(required):
        raise ValueError("Incomplete, repeated or unexpected ACT pair")
    for r in rows:
        for arm in ARMS:
            if str(r[arm]) != ("0" if r[arm + "_failures"] else "1"):
                raise ValueError(f"Inconsistent physics verdict for {arm} at {r['stem']}")
        if not (0 <= float(r["max_initial_error"]) <= 1e-4 and
                0 <= float(r["rgb_mae"]) <= 255 and 0 < float(r["order_margin"]) <= 255):
            raise ValueError(f"Initial state or camera mismatch at {r['stem']}")
    summaries = []
    for split in SPLITS:
        for seed in (*SEEDS, "all"):
            subset = [r for r in rows if r["split"] == split and
                      (seed == "all" or int(r["seed"]) == seed)]
            c = Counter((int(r["repeat"]), int(r["omni100"])) for r in subset)
            summaries.append(dict(split=split, seed=seed, pairs=len(subset), repeat=c[1,0]+c[1,1],
                                  omni100=c[0,1]+c[1,1], omni100_only=c[0,1], repeat_only=c[1,0],
                                  both_pass=c[1,1], both_fail=c[0,0],
                                  identical_initial_rgb=sum(float(r["rgb_mae"]) == 0 for r in subset),
                                  max_initial_error=max(float(r["max_initial_error"]) for r in subset)))
    return summaries


def display(rows, summaries):
    print("Independent ACT retest · 111 layouts × 3 training seeds · 666 episodes")
    for r in summaries:
        print(f"{r['split']:10} {r['seed']:>4}   repeat {r['repeat']}/{r['pairs']}   "
              f"omni100 {r['omni100']}/{r['pairs']}   "
              f"repeat only {r['repeat_only']}   omni100 only {r['omni100_only']}   "
              f"both {r['both_pass']}   neither {r['both_fail']}")
    mae = [float(r["rgb_mae"]) for r in rows]
    print(f"First-frame RGB MAE (0–255) · mean {mean(mae):.3f} · "
          f"p95 {quantiles(mae, n=100, method='inclusive')[94]:.3f} · "
          f"{mae.count(0)}/{len(rows)} identical · recorded order best for all pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=EVIDENCE, help="Directory of paired and summary CSVs")
    folder = parser.parse_args().records
    rows = table(folder / "pairs.csv")
    summaries = summarize(rows)
    if render(summaries) != (folder / "summary.csv").read_text():
        raise ValueError("Independent ACT summary differs from paired records")
    if folder.resolve() == EVIDENCE:
        for name, sha in read(EVIDENCE / "sha256.json").items():
            if digest(EVIDENCE / name) != sha:
                raise ValueError(f"Changed retest input or record {name}")
    display(rows, summaries)
