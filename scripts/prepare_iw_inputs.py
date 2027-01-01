"""Check pinned public inference inputs or fetch missing files into an external workspace."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REPO = Path(__file__).resolve().parents[1]
INPUTS = json.loads((REPO / "configs/iw_inputs.json").read_text())


def fetch(root, name, entry):
    repo, commit, filename = (entry[k] for k in ("repo", "revision", "file"))
    if name == "robodojo.json":
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{filename}"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("Unexpected normalization file")
        root.mkdir(exist_ok=True, parents=True)
        with (root / name).open("xb") as stream:
            stream.write(data)
    else:
        from huggingface_hub import hf_hub_download
        directory = root / "checkpoints" if name.startswith("checkpoints/") else root / "assets" / repo
        hf_hub_download(repo, filename, revision=commit, local_dir=directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Directory outside this checkout")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing files only (about 31 GB)")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.fetch and root.is_relative_to(REPO):
        parser.error("Download into an external workspace")
    bad = []
    for name, entry in INPUTS.items():
        path = root / name
        if args.fetch and not path.exists():
            fetch(root, name, entry)
        if not path.is_file():
            bad.append(f"missing {name}")
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                bad.append(f"SHA-256 mismatch {name}")
    if bad:
        raise SystemExit("\n".join(bad))
    print(f"Verified {len(INPUTS)} public files including release P, RynnBrain, Wan and X5 normalization.")


if __name__ == "__main__":
    main()
