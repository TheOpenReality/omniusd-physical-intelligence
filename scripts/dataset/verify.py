"""Check an X5 release and read one actual mini-batch across the input datasets."""
import argparse
import json
from pathlib import Path

import numpy as np

from joint import JointX5, Pi05Frames
from x5 import LEGACY_FRAMES, digest, require


def smoke(pool, full=False):
    indices = sorted(set(pool.boundaries + [1399, 5339, 5340, 9999, len(pool)-1]))
    if full:
        for i in range(len(pool)):
            pool[i]
    samples = [pool[i] for i in indices]
    images = np.stack([pool.rgb(i, 0) for i in indices])
    states = np.stack([s["state"][0] for s in samples])
    actions = np.stack([s["action"][:32] for s in samples])
    require(actions.shape[1:] == (32, 14), "Incomplete 32-step window")
    return dict(episodes=len(pool), frames=pool.frames, tasks=len(pool.tasks), checked_all_numeric=full,
                samples=indices, rgb=list(images.shape), state=list(states.shape), action=list(actions.shape),
                task_remap=[(i, pool.rows[i]["task_index"], pool.rows[i]["global_task"]) for i in indices])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--extra", type=Path, action="append", default=[], help="Additional verified datasetN")
    p.add_argument("--index-out", type=Path, help="Write a new combined JSONL index, without copying videos")
    p.add_argument("--full", action="store_true", help="Check all release files and all numeric episodes")
    args = p.parse_args()
    if args.full:
        for line in (args.dataset / "SHA256SUMS").read_text().splitlines():
            expected, name = line.split("  ", 1)
            path = args.dataset / name
            require(path.resolve().is_relative_to(args.dataset.resolve()) and digest(path) == expected, name)
    pool = JointX5(args.dataset, *args.extra)
    require(pool.rows[9999]["global_start"] + pool.rows[9999]["length"] == LEGACY_FRAMES, "Legacy length")
    result = smoke(pool, full=args.full)
    if args.extra:
        policy = Pi05Frames(pool)
        frames = [int(pool.rows[i]["global_start"]) for i in pool.boundaries] + [len(policy)-1]
        prompts = policy.prompts(frames)
        state, rgb, action, masks = policy.read(frames)
        require(prompts[-1] == pool.rows[-1]["task"] and masks[-1].sum() == 1, "Bad episode end")
        require(np.all(action[-1] == action[-1, 0]), "End padding mismatch")
        result["pi05"] = dict(starts=frames, rgb=list(rgb.shape), state=list(state.shape),
                               action=list(action.shape), valid=masks.sum(axis=1).tolist())
    if args.index_out is not None:
        require(not args.index_out.resolve().is_relative_to(args.dataset.resolve()), "Write index outside release")
        pool.write_index(args.index_out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
