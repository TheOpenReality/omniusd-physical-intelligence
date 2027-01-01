"""Read the fixed six-task curriculum and the indexed X5 pickup archive."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import rebuild_pi05_orders as recipes  # noqa: E402

SPEC = json.loads((recipes.ROOT / "orders.json").read_text())
BOUNDARY = recipes.BOUNDARY
RUNS = ("common", *SPEC["runs"])
VIEWS = ("high", "left_wrist", "right_wrist")


def schedule(name):
    official = recipes.inputs(SPEC, "official.csv")
    omni = recipes.inputs(SPEC, "inventory.csv")
    return recipes.schedules(SPEC, omni, official)[name]


def metadata(source):
    """Match upstream task text to the immutable training roster in curriculum order."""
    folder = source / "meta"
    info = json.loads((folder / "info.json").read_text())
    with (folder / "tasks.jsonl").open() as stream:
        tasks = {row["task_index"]: row["task"] for row in map(json.loads, stream)}
    with (folder / "episodes.jsonl").open() as stream:
        episodes = {row["episode_index"]: row for row in map(json.loads, stream)}
    rows = recipes.inputs(SPEC, "official.csv")
    for row in rows:
        i = int(row["episode"])
        prompt = tasks[i // 100]
        if (episodes[i]["tasks"], episodes[i]["length"]) != ([prompt], row["length"]):
            raise ValueError(f"Unexpected official metadata at episode {i}")
        row["prompt"] = prompt
    return info, rows


def decode(source, cache):
    """Decode official frames once, keeping the three views in high/left/right order."""
    import av
    import pyarrow.parquet as pq

    info, rows = metadata(source)
    cache.mkdir(parents=True, exist_ok=False)
    rgb = np.lib.format.open_memmap(cache / "rgb.npy", mode="w+", dtype="u1",
                                    shape=(BOUNDARY, 3, 192, 256, 3))
    vectors = np.empty((2, BOUNDARY, 14), dtype="f")
    start = 0
    for k, row in enumerate(rows):
        i, n = int(row["episode"]), row["length"]
        fields = dict(episode_index=i, episode_chunk=i // info["chunks_size"])
        tab = pq.ParquetFile(source / info["data_path"].format(**fields)).read()
        for key, expected in (("episode_index", i), ("task_index", i // 100),
                              ("frame_index", np.arange(n))):
            if len(tab) != n or not np.all(tab[key].to_numpy() == expected):
                raise ValueError(f"Invalid episode {i} column {key}")
        if not np.allclose(tab["timestamp"].to_numpy(), np.arange(n) / 25, atol=2e-6):
            raise ValueError(f"Timing mismatch at episode {i}")
        for j, key in enumerate(("observation.state", "action")):
            values = tab[key].combine_chunks().flatten().to_numpy().reshape(n, 14)
            if values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError(f"Invalid episode {i} column {key}")
            vectors[j, start:start+n] = values
        for j, view in enumerate(VIEWS):
            path = info["video_path"].format(video_key="observation.images.cam_" + view, **fields)
            with av.open(str(source / path)) as video:
                track = video.streams.video[0]
                if (track.average_rate, track.width, track.height) != (25, 640, 480):
                    raise ValueError(path)
                count = 0
                for t, frame in enumerate(video.decode(track)):
                    if t >= n or abs(frame.time - t / 25) >= 1e-4:
                        raise ValueError(f"Video alignment mismatch in {path}")
                    rgb[start+t, j] = frame.reformat(width=256, height=192, format="rgb24").to_ndarray()
                    count += 1
                if count != n:
                    raise ValueError(f"Incomplete video {path}")
        start += n
        if k % 20 == 0:
            print(f"Decoded {k+1}/{len(rows)} episodes", flush=True)
    rgb.flush()
    np.save(cache / "vectors.npy", vectors)
    (cache / "episodes.json").write_text(json.dumps(rows, ensure_ascii=False))


class Frames:
    def __init__(self, cache, x5):
        rows = json.loads((cache / "episodes.json").read_text())
        expected = recipes.inputs(SPEC, "official.csv")
        if [dict(episode=r["episode"], length=r["length"]) for r in rows] != expected:
            raise ValueError("RoboDojo cache has the wrong episode order")
        self.ends = np.cumsum([r["length"] for r in rows])
        self.prompts = [r["prompt"] for r in rows]
        self.state, self.action = np.load(cache / "vectors.npy", mmap_mode="r")
        self.rgb = np.load(cache / "rgb.npy", mmap_mode="r")
        if x5 is not None:
            from dataset.joint import JointX5, Pi05Frames

            pool = JointX5(x5)
            inventory = recipes.inputs(SPEC, "inventory.csv")
            if [(r["source_id"], r["length"]) for r in pool.rows] != [
                (r["source_id"], r["length"]) for r in inventory
            ]:
                raise ValueError("TheOmniUSD source IDs do not match the training order")
            self.omni = Pi05Frames(pool)

    def read(self, indices):
        # Index the two data sources separately, then restore every original batch slot.
        n = len(indices)
        state = np.empty((n, 14), dtype="f")
        rgb = np.empty((n, 3, 192, 256, 3), dtype="u1")
        actions = np.empty((n, 50, 14), dtype="f")
        prompts = np.empty(n, dtype=object)
        official = indices < BOUNDARY
        if official.any():
            pos = indices[official]
            ep = np.searchsorted(self.ends, pos, side="right")
            steps = np.minimum(pos[:, None] + np.arange(50), self.ends[ep, None] - 1)
            actions[official] = self.action[steps]
            state[official], rgb[official] = self.state[pos], self.rgb[pos]
            prompts[official] = [self.prompts[i] for i in ep]
        if (~official).any():
            pos = indices[~official] - BOUNDARY
            # The original objective supervises repeated final actions, including the padded tail.
            state[~official], rgb[~official], actions[~official], _ = self.omni.read(pos)
            prompts[~official] = self.omni.prompts(pos)
        return state, rgb, actions, prompts.tolist()
