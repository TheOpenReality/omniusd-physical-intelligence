"""Verify the selected tar members and restore the standard LeRobot video tree in place."""
import argparse
import hashlib
import os
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from x5 import PACK, VIEWS, archive, digest, lines, require, video


def members(path, start, rows):
    """Reject redirects, links and extra members. Only return whitelisted file bytes."""
    with tarfile.open(path, "r:") as tf:
        for i, record in enumerate(rows, start):
            for view in VIEWS:
                item = tf.next()
                name = video(i, view)
                require(item and item.isfile() and item.name == name and 0 < item.size < (64 << 20),
                        f"Bad tar member, expected {name}")
                data = tf.extractfile(item).read()
                sha = record["videos"][view]["sha256"]
                require(hashlib.sha256(data).hexdigest() == sha, f"Bad MP4 hash for {name}")
                yield i, view, name, data
        require(tf.next() is None, f"Extra tar entries in {path}")


def restore(root, start, rows):
    path = root / archive(start)
    for i, view, name, data in members(path, start, rows):
        target = root / name
        require(target.resolve() == target, f"Refusing symlink {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            require(digest(target) == rows[i-start]["videos"][view]["sha256"],
                    f"Conflicting existing file {target}")
            continue
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
            f.write(data)
        os.replace(f.name, target)
    print("Restored", path, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--part", action="append", type=int, help="Zero-based archive, repeatable. Default all.")
    args = p.parse_args()
    root = args.dataset.resolve()
    rows = lines(root / "episodes.jsonl")
    require(len(rows) == 10000, "Expected scale10k")
    parts = set(args.part or range(len(rows)//PACK))
    require(min(parts) >= 0 and max(parts) < len(rows)//PACK, "Invalid part")
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(restore, root, base, rows[base:base+PACK])
                for base in range(0, len(rows), PACK) if base//PACK in parts]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
