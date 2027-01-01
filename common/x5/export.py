"""Shared X5 camera, action and episode serialization for LeRobot."""
import hashlib
import json
import numpy as np
import pyarrow as pa

FPS, W, H, CHUNK = 25, 640, 480, 1000
CAMERAS = [f"observation.images.cam_{name}" for name in ("high", "left_wrist", "right_wrist")]
DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
JOINTS = [f"{side}_joint_{j}" for side in ("left", "right") for j in range(7)]
VECTOR = dict(dtype="float32", shape=[14], names=[JOINTS])
IMAGE = dict(dtype="video", shape=[3, H, W], names=["channels", "height", "width"], info={
    "video.height": H, "video.width": W, "video.codec": "h264", "video.pix_fmt": "yuv420p",
    "video.is_depth_map": False, "video.fps": FPS, "video.channels": 3, "has_audio": False,
})
FEATURES = {
    "observation.state": VECTOR, "action": VECTOR, **dict.fromkeys(CAMERAS, IMAGE),
    "timestamp": dict(dtype="float32", shape=[1], names=None),
    **dict.fromkeys(("frame_index", "episode_index", "index", "task_index"),
                    dict(dtype="int64", shape=[1], names=None)),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, obj):
    tmp = path.with_suffix(".part")
    with tmp.open("w") as stream:
        if path.suffix == ".jsonl":
            for row in obj:
                print(json.dumps(row, allow_nan=False), file=stream)
        else:
            json.dump(obj, stream, indent=2, allow_nan=False)
    tmp.replace(path)


def episode_paths(root, i):
    args = dict(episode_index=i, episode_chunk=i // CHUNK)
    return [root / DATA.format(**args), *(root / VIDEO.format(**args, video_key=k) for k in CAMERAS)]


def episode_table(source, i, offset):
    with np.load(source) as z:
        state, action = (z[k].astype(np.float32) for k in ("state", "action"))
    # The CPU renderer flushes float32 subnormals to zero. Do this explicitly
    # for near-zero return-to-home residuals even when reading without it.
    state[np.abs(state) < np.finfo(np.float32).tiny] = 0
    n = len(state)
    if not n or state.shape != (n, 14) or action.shape != (n, 14) or not (
            np.isfinite(state).all() and np.isfinite(action).all()):
        raise ValueError(f"{source}: expected matching finite T x 14 state and action")
    frame = np.arange(n, dtype=np.int64)
    columns = {
        "observation.state": state, "action": action, "timestamp": (frame / FPS).astype("float32"),
        "frame_index": frame, "episode_index": np.full_like(frame, i), "index": frame + offset,
        "task_index": np.zeros_like(frame),
    }
    fields, arrays = {}, {}
    for key, values in columns.items():
        field = {"dtype": str(values.dtype), "_type": "Value"}
        if values.ndim == 2:
            fields[key] = dict(feature=field, length=14, _type="Sequence")
            arrays[key] = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), 14)
        else:
            fields[key], arrays[key] = field, pa.array(values)
    metadata = {"huggingface": json.dumps({"info": {"features": fields}})}
    return pa.table(arrays, metadata=metadata), columns


def stats(x, image=False):
    axes = (0, 2, 3) if image else 0
    result = {"count": [len(x)]}
    for k in ("min", "max", "mean", "std"):
        value = np.atleast_1d(getattr(x, k)(axis=axes))
        result[k] = (value[:, None, None] / 255 if image else value).tolist()
    return result
