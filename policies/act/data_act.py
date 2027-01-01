"""Prepare the three disjoint ACT splits. Read only in-episode 25 Hz windows."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os

import numpy as np

DATA = Path(os.environ["AO"]) / "data"
SOURCE = Path(os.environ["ACT_PICKUP"])
SPLITS = {"train": "target_train", "dev": "target_dev", "omni": "selected"}
CAMS = ("high", "left_wrist", "right_wrist")
SHAPE = (192, 256, 3)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_arrays(name, **arrays):
    tmp = DATA / f".{name}.{os.getpid()}.npz"
    np.savez(tmp, **arrays)
    path = DATA / f"{name}.npz"
    tmp.replace(path)
    return sha(path)


def camera(stem, i):
    return SOURCE / "rgb_cache" / f"{stem}-{i}.npy"


def prepare_episode(stem):
    import pyarrow.parquet as pq

    raw, replay, video = [load(SOURCE / "audit" / f"{stage}_{stem}.json")
                          for stage in ("raw", "replay", "video")]
    n = raw["frames"]
    assert all(x["passed"] and x["stem"] == stem and x["frames"] == n
               for x in (raw, replay, video))
    assert raw["control"] == "regular" and raw["sha256"] == video["raw_sha256"]
    assert all(raw[k] == replay[k] for k in ("name", "seed", "side", "control"))
    path = SOURCE / "actions" / f"{stem}.parquet"
    assert sha(path) == raw["parquet_sha256"]
    tab = pq.ParquetFile(path).read(use_threads=False)
    assert np.array_equal(tab["frame_index"].to_numpy(), np.arange(n))
    assert np.allclose(tab["timestamp"].to_numpy(), np.arange(n) / 25, rtol=0, atol=1e-6)
    state, action = [tab[k].combine_chunks().values.to_numpy().reshape(n, 14)
                     for k in ("observation.state", "action")]
    assert all(x.dtype == np.float32 and np.isfinite(x).all() for x in (state, action))
    assert np.array_equal(action, np.load(str(path) + ".actions.npy"))
    views = []
    for i in range(3):
        path = camera(stem, i)
        rgb = np.load(path, mmap_mode="r")
        assert rgb.dtype == np.uint8 and rgb.shape == (n, *SHAPE)
        views.append(sha(path))
    info = {k: raw[k] for k in ("stem", "name", "seed", "side", "frames", "parquet_sha256")}
    return state, action, dict(info, rgb_hashes=views)


def prepare():
    if not __debug__:
        raise RuntimeError("Data checks require normal Python mode")
    DATA.mkdir(exist_ok=True, parents=True)
    if (DATA / "ready.json").exists():
        raise FileExistsError("Use a fresh AO directory to prepare a new dataset")
    design = {k: load(SOURCE / "plan" / f"{k}_0_0_0.json") for k in ("target", "test")}
    target = {row["stem"]: row for row in design["target"]}
    target_assets = {r["name"] for r in target.values()}
    test_assets = {r["name"] for r in design["test"]}
    assert len(target_assets) == len(test_assets) == 4 and target_assets.isdisjoint(test_assets)
    assert len(target) == len(design["test"]) == 80
    all_stems = [e["stem"] for e in design["test"]] + load(SOURCE / "target_reserve.json")
    assert len(all_stems) == len(set(all_stems))
    all_seeds = [e["seed"] for e in design["test"]] + [target[k]["seed"] for k in all_stems[80:]]
    trajectory_hashes = []
    summaries = {}
    for split, group in SPLITS.items():
        ids = load(SOURCE / f"{group}.json")
        assert len(ids) == {"train": 40, "dev": 8, "omni": 100}[split]
        with ThreadPoolExecutor(max_workers=4) as workers:
            rows = list(workers.map(prepare_episode, ids))
        states, actions, episodes = zip(*rows)
        state, action = np.concatenate(states), np.concatenate(actions)
        lengths = np.asarray([e["frames"] for e in episodes], dtype=np.int64)
        assert len(state) == len(action) == lengths.sum()
        assert [e["stem"] for e in episodes] == ids
        assets = set(e["name"] for e in episodes)
        assert test_assets.isdisjoint(assets)
        if split == "omni":
            assert assets.isdisjoint(target_assets) and len(assets) == 30
            assert Counter(e["side"] for e in episodes) == {0: 50, 1: 50}
        else:
            quota = 5 if split == "train" else 1
            assert Counter((e["name"], e["side"]) for e in episodes) == Counter(
                {(name, side): quota for name in target_assets for side in (0, 1)})
            for e in episodes:
                assert all(e[k] == target[e["stem"]][k] for k in ("name", "side", "seed"))
        trajectory_hashes.extend(e["parquet_sha256"] for e in episodes)
        all_stems.extend(ids)
        all_seeds.extend(e["seed"] for e in episodes)
        if split == "train":
            stats = {}
            for key, x in (("state", state), ("action", action)):
                stats[key + "_mean"] = x.mean(axis=0, dtype=np.float64).astype(np.float32)
                stats[key + "_std"] = x.std(axis=0, dtype=np.float64).clip(min=1e-4).astype(np.float32)
            stats_sha = save_arrays("stats", **stats)
        file_sha = save_arrays(split, state=state, action=action, lengths=lengths, ids=ids)
        summaries[split] = dict(episodes=len(ids), frames=len(state), assets=len(assets),
                                sha256=file_sha, records=episodes)
        print(f"{split}: {len(ids)} episodes, {len(state)} frames, {len(assets)} assets")
    assert len(all_stems) == len(set(all_stems)) == len(set(all_seeds))
    assert len(trajectory_hashes) == len(set(trajectory_hashes)) == 148
    receipt = dict(passed=True, splits=summaries, stats_sha256=stats_sha, stats_split="train",
                   cameras=CAMS, frame_shape=SHAPE, fps=25, unseen_assets=sorted(test_assets))
    tmp = DATA / f".ready.{os.getpid()}.json"
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    tmp.replace(DATA / "ready.json")


class Episodes:
    """Indexed X5 examples. Preload three RGB views in host RAM, or memory-map them."""

    def __init__(self, split="train", chunk_size=50, preload=True):
        if split not in SPLITS or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError((split, chunk_size))
        self.split = split
        self.chunk_size = chunk_size
        ready = load(DATA / "ready.json")
        part = ready["splits"][split]
        file = DATA / f"{split}.npz"
        if not ready["passed"] or part["sha256"] != sha(file):
            raise ValueError(f"Invalid ACT data for {split}")
        records = part["records"]
        with np.load(file) as x:
            self.ids = x["ids"].tolist()
            self.lengths = x["lengths"]
            self.state = x["state"]
            self.action = x["action"]
        self.ends = np.cumsum(self.lengths)
        self.starts = self.ends - self.lengths
        self._end_at = np.repeat(self.ends, self.lengths)
        self._rgb = np.empty((len(self), 3, *SHAPE), dtype=np.uint8) if preload else None

        def load_views(j):
            stem = self.ids[j]
            arrays = []
            for i in range(3):
                path = camera(stem, i)
                if sha(path) != records[j]["rgb_hashes"][i]:
                    raise ValueError(f"Changed RGB cache {path}")
                frame = np.load(path, mmap_mode=None if preload else "r")
                if frame.shape != (self.lengths[j], *SHAPE) or frame.dtype != np.uint8:
                    raise ValueError(f"Bad RGB array {path}")
                if preload:
                    self._rgb[self.starts[j]:self.ends[j], i] = frame
                else:
                    arrays.append(frame)
            return arrays

        with ThreadPoolExecutor(max_workers=4) as pool:
            self._views = list(pool.map(load_views, range(len(self.ids))))

    def __len__(self):
        return len(self.state)

    def read(self, indices):
        """Return state[B,14], RGB[B,3,H,W,3], actions[B,T,14], valid[B,T]."""
        idx = np.asarray(indices)
        if (idx.ndim != 1 or idx.dtype.kind not in "iu" or (idx < 0).any()
                or (idx >= len(self)).any()):
            raise IndexError("Expected in-range integer frame indices")
        idx = idx.astype(np.int64, copy=False)
        if self._rgb is not None:
            rgb = self._rgb[idx]
        else:
            rgb = np.empty((len(idx), 3, *SHAPE), dtype=np.uint8)
            for row, (t, j) in enumerate(zip(idx, np.searchsorted(self.ends, idx, side="right"))):
                for i, view in enumerate(self._views[j]):
                    rgb[row, i] = view[t - self.starts[j]]
        end = self._end_at[idx, None]
        times = idx[:, None] + np.arange(self.chunk_size)
        return self.state[idx], rgb, self.action[np.minimum(times, end - 1)], times < end


if __name__ == "__main__":
    prepare()
