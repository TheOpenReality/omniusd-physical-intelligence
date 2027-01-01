"""Build an uncompressed memory-mapped RGB cache for 540 RoboDojo training episodes."""
import argparse
import os
from pathlib import Path

from frames import decode, metadata

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Root of RoboDojo_lerobot_v21_video")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if args.metadata_only:
        _, rows = metadata(args.source)
        print(len(rows), "official episodes,", sum(r["length"] for r in rows), "frames")
    else:
        decode(args.source, Path(os.environ["THEOMNIUSD_WORKDIR"]) / "cache/pi05/official")
