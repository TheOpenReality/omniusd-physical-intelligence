"""Contracts shared by the legacy X5 exporter and future trajectory readers."""
import hashlib
import json
from collections import Counter
from pathlib import Path

VIEWS = tuple(f"observation.images.cam_{v}" for v in ("high", "left_wrist", "right_wrist"))
CHUNK = 1000
PACK = 500
FPS = 25
LEGACY_HASH = "0988e291af573c7b7bd36687c85a435c08aba14c6ff47a27182292083bd99e48"
LEGACY_FRAMES = 1400975


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def text_file(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(text_file(path))


def lines(path):
    return [json.loads(line) for line in text_file(path).splitlines()]


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def archive(index):
    return f"archives/videos-{index // PACK:03d}.tar"


def video(index, view):
    return f"videos/{view}/chunk-{index // CHUNK:03d}/file-{index % CHUNK:03d}.mp4"


def paired(records):
    ids = [r["source_id"] for r in records]
    require(len(ids) > 0 and len(ids) % 2 == 0 and len(set(ids)) == len(ids), "Bad episode ID list")
    require(len({r["action_sha256"] for r in records}) == len(ids), "Repeated action trajectory")
    for a, b in zip(records[::2], records[1::2]):
        first = a["source_id"]
        require(first.endswith("A") and b["source_id"] == first[:-1] + "B", f"Split pair at {first}")
        require(a["task"] != b["task"] and a["name"] != b["name"], f"Ambiguous pair at {first}")


def legacy(root):
    """Require the exact roster seen by scale10k. Remap compacted part03 by source ID."""
    pi = Path(root) / "outputs/pi05_check"
    snapshot = pi / "dec22/data"
    roster = snapshot / "selected.jsonl"
    require(digest(roster) == LEGACY_HASH, "Expected the locked scale10k roster")
    done = load(snapshot / "done.json")
    require(done["passed"] is True and digest(snapshot / "selection.json") == done["selection_sha256"],
            "Missing original selection receipt")
    records = lines(roster)
    require(len(records) == 10000 and sum(r['length'] for r in records) == LEGACY_FRAMES, "Bad counts")
    paired(records)
    heldout = set(load(snapshot / "selection.json")["heldout"])
    require(len(heldout) == 60 and not heldout.intersection(r["source_id"] for r in records),
            "Held-out table present")
    for pack in Counter(r["pack"] for r in records):
        actual = pack.replace("shards/part03/dataset1000", "closed8998/part03/dataset998")
        ids = load(pi / actual / "ids.json")
        lookup = {key: i for i, key in enumerate(ids)}
        require(len(ids) == len(lookup), f"Duplicate source IDs in {pack}")
        for r in records:
            if r["pack"] == pack:
                i = lookup[r["source_id"]]
                if pack == actual:
                    require(i == r["episode_index"], f"Stale episode index in {pack}")
                r["_path"] = pi / actual / "lerobot_v30"
                r["_index"] = i
    return records
