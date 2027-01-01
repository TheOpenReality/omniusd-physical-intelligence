"""Train-only, memory-mapped synthetic X5 stacking windows for InternW0-Delta."""
import hashlib
import json
from pathlib import Path
import torch

from paths import FULL
HERE = FULL / 'omni'
OUT = HERE.parents[1]
TASK = "Stack the three bowls together."
PROMPT = "A video recorded from a robot's point of view executing the following instruction: " + TASK
STRINGS = dict(prompt=PROMPT, video_layout="single", video_view_names="canvas",
               video_canvas_layout="robotwin",
               video_canvas_view_names="cam_high|cam_left_wrist|cam_right_wrist")


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def canonical(data):
    result = {k: v for k, v in data.items() if k != "task"}
    for k in ("vlm_context_cache", "vlm_mask_cache"):
        result[k] = result[k][:, :256]
    return result


class OmniStore:
    """Global IDs are consecutive rows of rows.json. No dev/test IDs are exposed."""
    def __init__(self, verify=False):
        meta = read(HERE / "inventory.json")
        raw = (HERE / "rows.json").read_bytes()
        check(hashlib.sha256(raw).hexdigest() == meta["rows_sha256"], "Changed rows.json")
        self.rows = json.loads(raw)
        self.files = meta["files"]
        self._maps = {}
        held = set(meta["excluded_seeds"])
        check(len(self.rows) == meta["windows"] and all(
            r["split"] == "train" and r["sample_id"] == i and r["seed"] not in held
            and 0 <= r["local"] < self.files[r["bank"]]["size"]
            for i, r in enumerate(self.rows)), "Invalid training manifest")
        txt = OUT / meta["text"]["path"]
        check(sha(txt) == meta["text"]["sha256"], "Changed text")
        self.text = load(txt)
        check(self.text["prompt"] == PROMPT, "Wrong text")
        if verify:
            for f in self.files.values():
                check(sha(OUT / f["path"]) == f["sha256"], f["path"])

    def __len__(self):
        return len(self.rows)

    def _bank(self, key):
        if key not in self._maps:
            info = self.files[key]
            path = OUT / info["path"]
            check(path.stat().st_size == info["bytes"], path)
            data = load(path)
            check(torch.equal(data["sample_id"], torch.arange(info["size"])), path)
            self._maps[key] = canonical(data)
        return self._maps[key]

    def batch(self, sample_ids, source="omni", inference=False):
        """Match intern_bowls FeatureStore.batch with global synthetic sample IDs."""
        check(source in ("omni", None), source)
        ids = torch.as_tensor(sample_ids, device="cpu")
        check(ids.ndim == 1 and ids.numel() and ids.dtype in (torch.long, torch.int), "Invalid IDs")
        order = ids.tolist()
        if min(order) < 0 or max(order) >= len(self):
            raise IndexError("Outside train IDs")
        selected = [(self._bank(r["bank"]), r["local"]) for r in (self.rows[i] for i in order)]
        batch = {}
        for k in selected[0][0]:
            if inference and k in ("action", "gt", "action_is_pad", "action_mask"):
                continue
            if k == "sample_id":
                batch[k] = ids.long().clone()
            elif inference and k == "video_latents":
                batch[k] = torch.stack([d[k][ix, :, :1] for d, ix in selected])
            elif inference and k == "image_is_pad":
                batch[k] = torch.stack([d[k][ix, :1] for d, ix in selected])
            else:
                batch[k] = torch.stack([d[k][ix] for d, ix in selected])
        if inference:
            batch["video_shape"][:, 1] = 1
        for k in ("context", "context_mask"):
            batch[k] = self.text[k].expand(len(order), *self.text[k].shape)
        batch.update({k: [v] * len(order) for k, v in STRINGS.items()})
        return batch
