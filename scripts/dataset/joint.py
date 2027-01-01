"""A read-only view over scale10k and any number of verified paired_v2 batches."""
import hashlib
import io
import json
import tarfile
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

if __package__:
    from .x5 import CHUNK, FPS, VIEWS, archive, digest, lines, load, paired, require, video
else:
    from x5 import CHUNK, FPS, VIEWS, archive, digest, lines, load, paired, require, video


@lru_cache(maxsize=4)
def frame_table(path):
    return pq.read_table(path).combine_chunks()


@lru_cache(maxsize=20)
def tar_index(path):
    with tarfile.open(path, "r:") as tf:
        return {m.name: (m.offset_data, m.size) for m in tf if m.isfile()}


def video_bytes(root, local, view, rec, archived):
    name = video(local, view)
    path = root / name
    if path.is_file() or not archived:
        data = path.read_bytes()
    else:
        shard = root / archive(local)
        start, size = tar_index(shard)[name]
        require(0 < size < (64 << 20), f"Unexpected MP4 size {name}")
        with shard.open("rb") as f:
            f.seek(start)
            data = f.read(size)
    require(hashlib.sha256(data).hexdigest() == rec["videos"][view]["sha256"], name)
    return data


class JointX5:
    """Joined indices are stable when extra datasets are appended in the same order."""

    def __init__(self, dataset, *extra):
        self.rows = []
        self.tasks = {}
        self.frames = 0
        self.boundaries = []
        for group, raw in enumerate([dataset, *extra]):
            d = Path(raw)
            recs = lines(d / "episodes.jsonl")
            root = d / "lerobot_v30" if group else d
            if group:
                receipt = load(d.parent / "checks/final_passed.json")
                require(receipt["passed"] is True and receipt["episodes"] == len(recs) and
                        receipt["receipts_sha256"] == digest(d / "episodes.jsonl") and
                        load(d / "ids.json") == [r["source_id"] for r in recs], f"Unverified batch {d}")
            else:
                require(len(recs) == 10000, "Expected the original training pool")
            info = load(root / "meta/info.json")
            require((info["codebase_version"], info["fps"], info["robot_type"], info["total_episodes"])
                    == ("v3.0", FPS, "dual_arx_x5", len(recs)), f"Wrong LeRobot contract {root}")
            tasks = pq.read_table(root / "meta/tasks.parquet").to_pydict()
            labels = dict(zip(tasks["task_index"], tasks["task"], strict=True))
            require(sorted(labels) == list(range(info["total_tasks"])) and len(labels) == len(set(labels.values())),
                    f"Ambiguous task vocabulary {root}")
            for key in ("observation.state", "action"):
                require(info["features"][key]["shape"] == [14], key)
            for key in VIEWS:
                require(info["features"][key]["shape"] == [3, 480, 640], key)
            if not group:
                self.tasks.update({text: t for t, text in labels.items()})
            fields = ["episode_index", "tasks", "length", "data/file_index", "data/chunk_index",
                      "dataset_from_index", "dataset_to_index"]
            fields.extend(f"videos/{k}/{f}" for k in VIEWS for f in ("file_index", "chunk_index", "from_timestamp", "to_timestamp"))
            entries = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet", columns=fields).to_pylist()
            self.boundaries.append(len(self.rows))
            start = file_start = 0
            last_file = -1
            for i, (r, e) in enumerate(zip(recs, entries, strict=True)):
                rid = r["source_id"]
                n = r["length"]
                require(r["episode_index"] == i == e["episode_index"] and labels[r["task_index"]] == r["task"] and
                        e["tasks"] == [r["task"]] and e["length"] == n and e["data/chunk_index"] == 0 and
                        start == e["dataset_from_index"] and start+n == e["dataset_to_index"], rid)
                for k in VIEWS:
                    require((e[f"videos/{k}/chunk_index"], e[f"videos/{k}/file_index"]) == divmod(i, CHUNK) and
                            e[f"videos/{k}/from_timestamp"] == 0 and
                            abs(e[f"videos/{k}/to_timestamp"]-n/FPS) < 1e-6, rid)
                file = e["data/file_index"]
                if file != last_file:
                    require(file == last_file+1, f"Data files out of order in {root}")
                    file_start, last_file = start, file
                r.update(_root=root, _local=i, _group=group, _file=file, _offset=start-file_start,
                         _start=start, global_index=len(self.rows), global_start=self.frames,
                         global_task=self.tasks.setdefault(r["task"], len(self.tasks)))
                self.rows.append(r)
                self.frames += n
                start += n
            require(info["total_frames"] == start, f"Frame count mismatch {root}")
        paired(self.rows)

    def write_index(self, output):
        """Persist source-qualified offsets. Keep deployment paths and operator logs private."""
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as out:
            for r in self.rows:
                # Production v2 uses original named9000 template IDs. Preserve the family
                # when assigning entire A/B layouts to splits, even across different seeds.
                rid = r["source_id"]
                family = ("named9000_" + r["stem"][:-1]) if r["_group"] else rid[:-1]
                row = dict(episode_index=r["global_index"], start=r["global_start"], length=r["length"],
                           task_index=r["global_task"], task=r["task"], source_id=rid, layout=rid[:-1],
                           template_group=family, batch=r["_group"], local_episode=r["_local"],
                           local_task=r["task_index"], action_sha256=r["action_sha256"],
                           state_sha256=r["state_sha256"])
                print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=out)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        """Read a complete episode and return only observations, actions, task and global identifiers."""
        r = self.rows[index]
        path = r["_root"] / f'data/chunk-000/file-{r["_file"]:03d}.parquet'
        n = r["length"]
        tab = frame_table(path).slice(r["_offset"], n)
        require(len(tab) == n and np.all(tab["task_index"].to_numpy() == r["task_index"]) and
                np.all(tab["episode_index"].to_numpy() == r["_local"]) and
                np.array_equal(tab["index"].to_numpy(), np.arange(r["_start"], r["_start"]+n)) and
                np.array_equal(tab["frame_index"].to_numpy(), np.arange(n)) and
                np.allclose(tab["timestamp"].to_numpy(), np.arange(n)/FPS, atol=1e-6, rtol=0), r["source_id"])
        out = dict(episode_index=r["global_index"], start=r["global_start"], task=r["task"], task_index=r["global_task"])
        for name, key in (("state", "observation.state"), ("action", "action")):
            array = tab[key].chunk(0).flatten().to_numpy().reshape(n, 14)
            require(array.dtype == np.float32 and np.isfinite(array).all() and
                    hashlib.sha256(array.tobytes()).hexdigest() == r[f"{name}_sha256"], r["source_id"])
            out[name] = array
        return out

    def rgb(self, index, t, *, policy_size=False):
        """Read uint8 RGB, optionally resized directly from YUV as in the scale10k cache."""
        r = self.rows[index]
        require(0 <= t < r["length"], "Outside episode")
        imgs = []
        for view in VIEWS:
            data = video_bytes(r["_root"], r["_local"], view, r, not r["_group"])
            with av.open(io.BytesIO(data)) as stream:
                track = stream.streams.video[0]
                track.thread_count = 1
                require(track.frames == r["length"] and track.average_rate == FPS, view)
                frame = next(f for j, f in enumerate(stream.decode(track)) if j == t)
                require(abs(float(frame.pts*frame.time_base)-t/FPS) < 1e-6, view)
                if policy_size:
                    imgs.append(frame.reformat(width=256, height=192, format="rgb24").to_ndarray())
                else:
                    imgs.append(frame.to_ndarray(format="rgb24"))
        result = np.stack(imgs)
        require(result.shape == ((3, 192, 256, 3) if policy_size else (3, 480, 640, 3)), "Invalid RGB geometry")
        return result


class Pi05Frames:
    """Reference implementation of the original frame-indexed prompts/read API, without a cache."""

    def __init__(self, pool):
        self.pool = pool
        self.ends = np.cumsum([r["length"] for r in pool.rows], dtype=np.int64)

    def __len__(self):
        return self.pool.frames

    def _locate(self, indices):
        idx = np.asarray(indices)
        require(idx.ndim == 1 and idx.size and np.issubdtype(idx.dtype, np.integer), "Expected frame indices")
        require(idx.min() >= 0 and idx.max() < len(self), "Frame index out of bounds")
        return np.searchsorted(self.ends, idx, side="right")

    def prompts(self, indices):
        return [self.pool.rows[i]["task"] for i in self._locate(indices)]

    def read(self, indices):
        states, images, actions, masks = [], [], [], []
        for index, i in zip(indices, self._locate(indices), strict=True):
            ep = self.pool[i]
            t = int(index) - ep["start"]
            steps = t + np.arange(50)
            n = len(ep["action"])
            states.append(ep["state"][t])
            images.append(self.pool.rgb(i, t, policy_size=True))
            actions.append(ep["action"][np.minimum(steps, n - 1)])
            masks.append(steps < n)
        return tuple(np.stack(column) for column in (states, images, actions, masks))
