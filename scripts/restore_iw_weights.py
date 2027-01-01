"""Verify the original A/B/C files or reconstruct them from an authorized local backup."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evaluation/robodojo/internw0_delta/evidence.json"
EXPECTED = json.loads(EVIDENCE.read_text())["checkpoint_sha256"]
PATCHES = {
    "A": "09c6e3bd467299334f9b3db1b479d463de09f35c8da1d94426b7d5531917fa72",
    "B": "e8992a2bbf929aabb64e1a4741835595dc08227849805204d3af2698665cd207",
}
BLOCK = 8 * 1024**2


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def decode(source, delta, writer):
    """Undo the backup's even/odd byte packing, including its last short block."""
    import numpy as np
    while block := source.read(BLOCK):
        patch = delta.read(len(block))
        if len(patch) != len(block):
            raise ValueError("Truncated checkpoint difference")
        values = np.frombuffer(bytearray(block), dtype=np.uint8)
        change = np.frombuffer(patch, dtype=np.uint8)
        mid = (len(block) + 1) // 2
        values[::2] ^= change[:mid]
        values[1::2] ^= change[mid:]
        writer.write(values)
    if delta.read(1):
        raise ValueError("Excess bytes in checkpoint difference")


def restore(snapshot, arm, dest):
    base = snapshot / "full/c3600/final.pt"
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "final.pt"
        with base.open("rb") as source, path.open("xb") as writer:
            if arm == "C":
                shutil.copyfileobj(source, writer, BLOCK)
            else:
                patch = snapshot / "patches" / f"{arm.lower()}3600-from-c3600.xor.zst"
                verify(patch, PATCHES[arm])
                command = ["zstd", "-q", "-dc", "--", str(patch)]
                with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
                    decode(source, proc.stdout, writer)
                    if proc.wait():
                        raise ValueError(f"Could not decompress {patch}")
        verify(path, EXPECTED[arm])
        os.link(path, dest)  # Never replace an existing weight file.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Root containing A, B and C directories")
    parser.add_argument("--snapshot", type=Path, help="Authorized backup with full/ and patches/. Omit to verify only.")
    parser.add_argument("--arms", nargs="+", choices=list("ABC"), default=list("ABC"))
    args = parser.parse_args()
    if args.snapshot:
        if args.weights.resolve().is_relative_to(ROOT):
            parser.error("Use a weights directory outside this repository")
        verify(args.snapshot / "full/c3600/final.pt", EXPECTED["C"])
    for arm in args.arms:
        dest = args.weights / arm / "final.pt"
        if not dest.exists() and args.snapshot:
            restore(args.snapshot, arm, dest)
        else:
            verify(dest, EXPECTED[arm])
        print(f"{arm} step 3600 verified {EXPECTED[arm]}", flush=True)


if __name__ == "__main__":
    main()
