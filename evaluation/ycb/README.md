# ACT closed-loop evaluation

## Check the independent retest offline

From the repository root, run with Python 3.11. This command needs no third-party packages, model weights or simulator.

```bash
python3 -B evaluation/ycb/retest.py
```

| Population | Original report, repeat → omni100 | Independent retest, repeat → omni100 | Retest, repeat only / omni100 only |
|---|---:|---:|---:|
| Four unseen YCB objects | 2/240 → 23/240 | 1/240 → 13/240 | 0 / 12 |
| Four familiar YCB objects in new poses | 12/93 → 21/93 | 5/93 → 18/93 | 2 / 15 |

The [report counts](../../results/act/reported.csv) are historical references. The original episode traces and the list of 31 reserve poses were unavailable. The [independent retest](../../results/act/retest/) reused the [development-selected weights](../../results/act/selected.csv) and shared normalization statistics. It involved no training or checkpoint selection. The training seeds 8121, 8123 and 8125 use steps 18,000, 18,000 and 16,000 respectively.

Each seed reuses 111 layouts. The 333 pairs cover 666 episodes. The [layout rule](../../data_generation/single_pickup/batch.py) and [YCB object order](../../data_generation/single_pickup/ycb_suite.json) define the two groups.

- `test` reconstructs the nominal unseen-object starts, 20 per object with indices 0 through 19.
- `supplement` uses indices 20 through 27 for the first three familiar objects and 20 through 26 for the fourth. These poses exclude all 80 earlier candidate starts, without filtering by expert success. The original `reserve` used expert-qualified starts. The two populations can differ in difficulty.

The original `train.npz` was unavailable. For both policies, upper bounds on joints 2 and 3 are the larger value across arms of the action mean plus three standard deviations, capped at π. The resulting bounds are 3.141593 and 2.954380 radians. These estimates and the replacement poses can affect absolute success rates.

### What the offline check establishes

[panel.json](../../results/act/retest/panel.json) fixes the 111 public YCB resets, object file hashes, visible mesh bounds, initial object positions and predicted head-camera mask statistics. [pairs.csv](../../results/act/retest/pairs.csv) contains one row per split, training seed and layout. Each policy's success flag must agree with its list of failed [physics checks](../../common/pickup/audit.py). The verifier checks complete pairing and recomputes every row in [summary.csv](../../results/act/retest/summary.csv), including ties and discordant pairs. It also verifies the [file digests](../../results/act/retest/sha256.json). Checking these records alone cannot reproduce the physics checks.

The raw audit matched scene metadata, initial object and robot transforms, joint positions and policy state across both branches and all three seeds. `max_initial_error` is the largest absolute difference from the first seed's repeat reset, zero throughout this run. Separate renderer sessions produced no byte-identical first RGB triples. The first-frame mean absolute error over three 480 × 640 views was 0.840 on a 0–255 scale, with a 95th percentile of 1.991. `order_margin` is the lowest error across the five other camera permutations minus the recorded order's error. It was positive for every pair. Small RGB differences could still affect actions.

## Rerun from selected weights and public YCB models

Use the [Linux environment setup](../../docs/SETUP.md) with the collection and simulation environments, RoboDojo, zero-delay rendering, the X5 robot and five desktop textures. The policy environment needs LeRobot ACT, PyTorch, safetensors, PyAV, NumPy, SciPy and PyArrow. The USD conversion needs NumPy and SciPy in the simulation environment. Keep assertions enabled. Use a short absolute workspace path for Unix sockets and allow at least 20 GiB for the traces. The procedure uses one GPU for the simulator and policy. The source collection, TheOmniUSD meshes, planner and training data are unnecessary for this panel.

Set `archive` to the authorized directory containing `outputs/act_ycb` as specified in [selected.csv](../../results/act/selected.csv). Supply all six checkpoints and the shared `data/stats.npz` there. They are external. Run in Bash with a fresh `ACT_PICKUP`. The explicit YCB fetch step contacts the [YCB project](https://ycb-benchmarks.s3.amazonaws.com/index.html) for any missing Google 16k archives. To run offline, prepopulate `$THEOMNIUSD_WORKDIR/cache/ycb` with the eight `<name>_google_16k.tgz` files.

```bash
export ACT_PICKUP="$THEOMNIUSD_WORKDIR/outputs/ycb-retest"
source policies/act/env.sh
mkdir -p "$ACT_PICKUP"
"$V/python" -B "$ACT_COLLECT/get_ycb.py"
usd_python "$ACT_COLLECT/ycb.py"
"$V/python" -B "$ACT_EVAL/run_retest.py" 8121 test --archive "$archive" \
    --batch "$L/act-plan" --prepare-only
```

The last command checks source, USD, texture, model and statistics hashes for one deployment, estimates controller limits and writes scene-only plans. Conversion differences may change USD hashes. Use matching files before proceeding. Each command requires a fresh seed/split directory. Keep the two-episode smoke run separate. The retest creates a portable Kit profile under each seed/split to prevent persistent simulator preferences from overriding the scene's CPU physics. The initial position tolerance stays at 0.05 mm. Allow extra startup time for shader compilation on the first run. Keep the workspace path short enough for a local Unix socket under `cache/tmp/`.

```bash
"$V/python" -Bu "$ACT_EVAL/run_retest.py" 8121 test --archive "$archive" \
    --batch "$L/act-smoke" --limit 1
batch="$L/act-retest"
for seed in 8121 8123 8125; do
    for split in test supplement; do
        "$V/python" -Bu "$ACT_EVAL/run_retest.py" "$seed" "$split" \
            --archive "$archive" --batch "$batch" || break 2
    done
done
"$V/python" -B "$ACT_EVAL/raw_retest.py" "$batch" --out "$L/act-records"
python3 -B evaluation/ycb/retest.py --records "$L/act-records"
```

The optional [raw verifier](raw_retest.py) runs on CPU and requires all six complete seed/split directories, including `design.json`, policy logs and requests, plans, geometry references, episode ledgers, trace arrays and RGB bytes. It checks the deployed checkpoint identities, every recorded action, camera samples, initial conditions and every episode score before exporting new tables. With no `--out`, it compares the recomputed records to the released retest. This comparison is intended for holders of the same traces. The reference audit used NumPy 1.26.0, SciPy 1.15.3 and PyArrow 21.0.0. Raw traces and images are excluded from the release.

## Evaluate a newly trained pair

For a separate experiment after [collection](../../data_generation/single_pickup/README.md) and [training](../../policies/act/README.md), use a fresh shell with the training workspace. This path uses the selected checkpoint receipt, controller maxima from the new YCB training actions and the remaining expert-qualified reserve poses. Reserve size can vary.

```bash
source policies/act/env.sh
for seed in 8121 8123 8125; do
    for split in test reserve; do
        "$V/python" -Bu "$ACT_EVAL/evaluate.py" "$seed" "$split" || break 2
    done
done
"$V/python" -B "$ACT_EVAL/summarize.py"
```

Each split writes `$AO/evaluation/<seed>/<split>/episodes.csv`. Append `--verify-only` to an evaluation command to rescore existing traces.

## Shared control and scoring

Each observation contains three RGB images and a 14-value state. Every 20 control steps the policy predicts 50 × 14 values. The controller blends overlapping chunks, applies a ten-step warmup and limits changes in joint and gripper commands. Every episode runs 160 steps at 25 Hz, with eight policy queries. Success requires every part to stay at least 10 cm above its initial height for the final second with two-finger contact, no table support and all remaining motion, contact and stability checks passing. All failed trials count.

The original rollout and scorer derive from `embodied/phase4/pickup/{rollout.py,score_policy.py}` and `embodied/phase5/act_ycb/v2/{run_control.py,verify_control.py}` at revision `dee992a`.
