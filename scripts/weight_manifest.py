"""List project-trained weights, or verify one local family using its published digests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def records():
    with (ROOT / "results/recipes/adapters.csv").open() as stream:
        for row in csv.DictReader(stream):
            yield "pi05", "adapter", row["run"], row["path"], row["sha256"]
    with (ROOT / "results/act/selected.csv").open() as stream:
        stats = set()
        for row in csv.DictReader(stream):
            key = f"{row['initial_seed']}_{row['condition']}"
            yield "act", "checkpoint", key, row["path"], row["sha256"]
            stats.add((row["stats"], row["stats_sha256"]))
        (normalization,) = stats
        yield "act", "normalization", "shared", *normalization
    evidence = ROOT / "evaluation/robodojo/internw0_delta/evidence.json"
    hashes = json.loads(evidence.read_text())["checkpoint_sha256"]
    for arm in "ABC":
        yield "internw0_delta", "checkpoint", arm, f"checkpoints/{arm}/final.pt", hashes[arm]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("pi05", "act", "internw0_delta"))
    parser.add_argument("--verify", type=Path, help="Check local files relative to this directory")
    args = parser.parse_args()
    entries = list(records())
    if len(entries) != 32 or len({r[3] for r in entries}) != 32:
        raise ValueError("Expected 31 distinct weight files and one normalization file")
    selected = [row for row in entries if not args.family or row[0] == args.family]
    if args.verify is None:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["family", "kind", "id", "path", "sha256"])
        writer.writerows(selected)
        return
    for _, _, _, name, expected in selected:
        path = args.verify / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Weight or normalization digest differs for {name}")
    print(f"Verified {len(selected)} indexed files for {args.family or 'all families'}.")


if __name__ == "__main__":
    main()
