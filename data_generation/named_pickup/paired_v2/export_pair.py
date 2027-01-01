"""Package a complete subrange with the original reader's V2.1 and V3.0 conventions."""
import copy
import hashlib
import os
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from third_party.robotwin.pose_validation import check_pose_finite
from catalogue import summaries, write_sheet
from export import CAMERAS, DATA, FEATURES, FPS, VIDEO, digest, episode_paths, episode_table, save_json, stats
from package import DATA3, VIDEO3, duplicate, merge
from stream import D, PLAN_SHA, commit_videos, final_video, plan, read, unpack


def load_pair(index, source):
    scene = plan["scenes"][index - 1]
    events = plan["episodes"][2*index-2:2*index]
    a, b = rows = [unpack(e) for e in events]
    assert [a["name"], b["name"]] == scene["targets"]
    assert a["task"] != b["task"] and a["run"] == b["run"]
    assert a["action_sha256"] != b["action_sha256"]
    for r in rows:
        for mode in ("raw", "replay"):
            trace = D / "tries" / r["run"] / f"{r['stem'][-1]}_{mode}.npz"
            with np.load(trace) as f:
                tips = f["links"][:, :, 6]
            for arm, side in enumerate(("left", "right")):
                # RoboTwin's vectorized finite-value gate is independent of quaternion order.
                pose = SimpleNamespace(p=tips[:, arm, :3], q=tips[:, arm, 3:])
                check_pose_finite(pose, side, f"{r['stem']} {mode} link6")
        r.update(source=source, source_id=f"{source}_{r['stem']}", draft=r["task"])
    for k in range(3):
        x, y = [np.load(D / "rgb_cache" / f"{r['stem']}-{k}.npy", mmap_mode="r")[0] for r in rows]
        assert np.array_equal(x, y)
    return rows


def package_episode(root, i, r, task_index, offset):
    run = D / "tries" / r["run"]
    let = r["stem"][-1]
    commit_videos(r, lambda k: run / let / (k.split("cam_")[-1] + ".mp4"), root, i)
    table, values = episode_table(run / (let + "_raw.npz"), i, offset)
    assert len(table) == r["length"]
    for col, stored in (("action", "action_sha256"), ("observation.state", "state_sha256")):
        assert hashlib.sha256(values[col].tobytes()).hexdigest() == r[stored]
    values["task_index"].fill(task_index)
    table = table.set_column(table.column_names.index("task_index"), "task_index", pa.array(values["task_index"]))
    data, *videos = episode_paths(root / "lerobot_v21", i)
    data.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, data)
    assert pq.ParquetFile(data).read().equals(table)
    r.update(task_index=task_index, episode_index=i, offset=offset, table_sha256=digest(data))
    entry = dict(episode_index=i, tasks=[r["task"]], length=len(table),
                 dataset_from_index=offset, dataset_to_index=offset+len(table))
    for prefix in ("data", "meta/episodes"):
        entry[f"{prefix}/chunk_index"] = entry[f"{prefix}/file_index"] = 0
    for k, video in zip(CAMERAS, videos, strict=True):
        duplicate(final_video(root, k, i), video)
        assert digest(video) == r["videos"][k]["sha256"]
        fields = dict(chunk_index=0, file_index=i, from_timestamp=0., to_timestamp=len(table)/FPS)
        entry.update({f"videos/{k}/{key}": v for key, v in fields.items()})
    quality = {k: stats(v) for k, v in values.items()}
    quality.update(r.pop("stats"))
    for k, fields in quality.items():
        entry.update({f"stats/{k}/{key}": v for key, v in fields.items()})
    return entry, table, values, quality, summaries(r)


def main():
    run = read(D / "run.json")
    assert run == plan["paired_v2"] and PLAN_SHA == os.environ["EXP_PLAN_SHA256"]
    n = 2*len(run["tables"])
    root = D / f"dataset{n}"
    if (D / "checks/final_passed.json").exists():
        if digest(root / "episodes.jsonl") != read(D / "checks/final_passed.json")["receipts_sha256"]:
            raise ValueError("Sealed manifest changed")
        print("Rechecking sealed dataset", root)
        return
    rows = [r for i in run["tables"] for r in load_pair(i, run["source"])]
    tasks = sorted({r["task"] for r in rows})
    assert len(tasks) == len({r["name"] for r in rows})
    assert n == len({r["action_sha256"] for r in rows}) == len({r["source_id"] for r in rows})
    assert len({r["run"] for r in rows}) == n//2
    offsets = np.cumsum([0] + [r["length"] for r in rows]).tolist()
    results = [package_episode(root, i, r, tasks.index(r["task"]), offsets[i]) for i, r in enumerate(rows)]
    meta, tables, values, measurements, summary = map(list, zip(*results))
    for a, b in zip(values[::2], values[1::2], strict=True):
        assert np.allclose(a["observation.state"][0], b["observation.state"][0], atol=1e-5)
    save_json(root / "episodes.jsonl", rows)
    save_json(root / "ids.json", [r["source_id"] for r in rows])
    write_sheet(root / "summary.csv", summary)
    shutil.copyfile(D / "checks/prompt_review.json", root / "prompt_review.json")
    features = copy.deepcopy(FEATURES)
    names = [f"{side}_joint_{j+1}" if j < 6 else f"{side}_jaw_cmd" for side in ("left", "right") for j in range(7)]
    for k in ("observation.state", "action"):
        features[k]["names"] = [names]
    info = dict(robot_type="dual_arx_x5", total_episodes=n, total_frames=offsets[-1],
                total_tasks=len(tasks), chunks_size=1000, fps=FPS, splits=dict(train=f"0:{n}"), features=features)
    v2 = root / "lerobot_v21/meta"
    v3 = root / "lerobot_v30"
    v2.mkdir(parents=True, exist_ok=True)
    (v3 / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
    save_json(v2 / "tasks.jsonl", [dict(task_index=i, task=t) for i, t in enumerate(tasks)])
    save_json(v2 / "episodes.jsonl", [dict(episode_index=i, tasks=[r["task"]], length=r["length"])
                                      for i, r in enumerate(rows)])
    save_json(v2 / "episodes_stats.jsonl", [dict(episode_index=i, stats=s) for i, s in enumerate(measurements)])
    save_json(v2 / "info.json", dict(info, codebase_version="v2.1", data_path=DATA, video_path=VIDEO,
                                     total_videos=3*n, total_chunks=1))
    pd.DataFrame({"task_index": range(len(tasks))}, index=pd.Index(tasks, name="task")).to_parquet(v3 / "meta/tasks.parquet")
    pq.write_table(pa.Table.from_pylist(meta), v3 / "meta/episodes/chunk-000/file-000.parquet")
    data = v3 / DATA3.format(chunk_index=0, file_index=0)
    data.parent.mkdir(parents=True, exist_ok=True)
    merged = pa.concat_tables(tables)
    pq.write_table(merged, data)
    assert pq.read_table(data).equals(merged)
    save_json(v3 / "meta/stats.json", merge(measurements, values))
    for k in ("observation.state", "action"):
        features[k]["names"] = names
    save_json(v3 / "meta/info.json", dict(info, codebase_version="v3.0", data_path=DATA3, video_path=VIDEO3,
                                          data_files_size_in_mb=100, video_files_size_in_mb=200))
    save_json(root / "collection.json", dict(episodes=n, tables=n//2, frames=offsets[-1], assets=len(tasks),
              min_lift_cm=min(r["min_target_cm"] for r in summary), max_other_drift_mm=max(r["max_other_drift_mm"] for r in summary),
              max_replay_diff_mm=max(r["replay_max_com_difference_mm"] for r in summary)))
    print("Exported", root.resolve())


if __name__ == "__main__":
    main()
