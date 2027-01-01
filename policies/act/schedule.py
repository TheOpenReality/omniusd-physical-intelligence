"""Shared schedule and paired checkpoint selection from the X5 ACT experiment."""
import math

import numpy as np

SEEDS = (8121, 8123, 8125)
ARMS = ("repeat", "omni100")
N, BATCH, EVERY = 10000, 16, 2000
CANDIDATES = tuple(range(N + EVERY, 2 * N + 1, EVERY))
EVAL_HORIZON = 20
TRAIN_CFG = dict(steps_per_phase=N, batch=BATCH, validation_every=EVERY, warmup=500, grad_clip=1.,
                 lr_end_factor=.1, optimizer="AdamW", optimizer_reset=True,
                 candidates=list(CANDIDATES), development_episodes=8, horizon=EVAL_HORIZON,
                 comparison="omni100 - repeat",
                 selection="Minimum mean of both development scores, earliest step breaks ties",
                 metric="For each demonstration, average valid normalized absolute errors over the first 20 "
                        "predicted frames. Equal weight for 12 joints and 2 grippers as two blocks. "
                        "Equal weight for the 8 development demonstrations. Clamp grippers as in deployment.")
SAMPLING = dict(per_batch={"all": 10, "startup": 3, "closing": 3},
                all="Cycles of independent permutations of every frame",
                startup="First 10 frames per trajectory",
                closing="20 starts from -12 through +7 relative to first gripper command below 0.90",
                overlap="Extra starts may also occur in the all-frame stream. Every batch is shuffled.")


def phase_map(seed):
    return {"repeat": ("train", seed+1), "omni100": ("omni", seed+1), "target": ("train", seed+2)}


def draw(rng, pool, count):
    """Cycle without replacement within each permutation, including a final truncated cycle."""
    return np.concatenate([rng.permutation(pool) for _ in range(math.ceil(count/len(pool)))])[:count]


def schedule(lengths, actions, seed, steps=N):
    assert sum(lengths) == len(actions) and actions.shape[1] == 14
    t0 = np.cumsum(lengths) - lengths
    first_close = []
    for start, n in zip(t0, lengths, strict=True):
        g = actions[start:start+n, 6::7].min(axis=1)
        at = np.flatnonzero(g < .90)
        assert len(at) and 12 <= at[0] < n-7
        first_close.append(int(start + at[0]))
    pools = dict(all=np.arange(len(actions)), startup=(t0[:, None] + np.arange(10)).ravel(),
                 closing=(np.array(first_close)[:, None] + np.arange(-12, 8)).ravel())
    rng = np.random.default_rng(seed)
    picks = [draw(rng, pools[k], width*steps).reshape(steps, width)
             for k, width in SAMPLING["per_batch"].items()]
    order = np.concatenate(picks, axis=1).astype(np.int32)
    labels = np.broadcast_to(np.repeat(np.arange(3, dtype=np.uint8),
                                       list(SAMPLING["per_batch"].values())), order.shape)
    perm = rng.permuted(np.broadcast_to(np.arange(BATCH), order.shape), axis=1)
    order = np.take_along_axis(order, perm, axis=1)
    labels = np.take_along_axis(labels, perm, axis=1)
    counts = np.bincount(order.ravel(), minlength=len(actions))
    assert order.shape == (steps, BATCH) and len(counts) == len(actions) and counts.min() > 0
    meta = dict(first_close_frame=(np.array(first_close)-t0).tolist(),
                frames=len(actions), windows=int(order.size), covered=int((counts > 0).sum()),
                min_draws=int(counts.min()), max_draws=int(counts.max()),
                pool_sizes={k: len(v) for k, v in pools.items()},
                startup_starts=int(np.isin(order, pools["startup"]).sum()),
                closing_starts=int(np.isin(order, pools["closing"]).sum()))
    return order, labels, meta


def balanced_scores(joints, grippers, denominators):
    assert np.all(denominators > 0) and np.isfinite(joints).all() and np.isfinite(grippers).all()
    j = joints / denominators
    g = grippers / denominators
    both = (j + g) / 2
    return dict(score=float(both.mean()), normalized_joint_mae_20=float(j.mean()),
                normalized_gripper_mae_20=float(g.mean()), per_episode=both.tolist(),
                valid_targets=int(denominators.sum()))


def choose(scores):
    assert set(scores) == set(ARMS)
    assert all(set(row) == set(CANDIDATES) for row in scores.values())
    means = {step: (scores["repeat"][step] + scores["omni100"][step])/2 for step in CANDIDATES}
    assert all(math.isfinite(x) and x >= 0 for x in means.values())
    return min(CANDIDATES, key=lambda i: (means[i], i)), means
