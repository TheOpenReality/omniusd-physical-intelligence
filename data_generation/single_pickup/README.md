# Single-object acquisition for ACT

This entry point collects **new** demonstrations. Exact paper replication requires the archived selection and the original simulation inputs. The new collector retains the single-object planner, YCB identities and split rule, dual-arm physics, replay and video gates. It offers a simple arm-balanced selector for TheOmniUSD. The earlier project also filtered candidate cohorts using additional perturbation and surface checks. A new run can have different trajectories, labels and success rates.

The [independent ACT retest](../../evaluation/ycb/README.md) can run with YCB models and the selected policies without TheOmniUSD assets. The original collection procedure below uses a local copy of the [asset library](../../docs/SETUP.md#theomniusd-assets).

## Collect

1. Set `THEOMNIUSD_WORKDIR` and install the [shared runtime](../../common/env.sh). Supply RoboDojo with its X5 URDF, `ARX.usd`, meshes, cuRobo configuration and materials, a compatible Isaac Lab / Isaac Sim 5.1 installation with cuRobo and zero-delay RTX rendering, and the TheOmniUSD asset directory including `manifest.json`. The USD environment needs NumPy, SciPy and trimesh. The video path requires FFmpeg with H.264 and the camera audit requires a C++17 compiler. The VLA environment uses [collection dependencies](../../requirements/collection.txt).
2. Supply a UTF-8 file with 30 unique TheOmniUSD IDs, one per line. Use small, movable Z-up assets with a feasible top-down pinch from either arm. Asset IDs are the `id` values in `inventory.jsonl` produced by the shared inventory script.
3. Run from the repository root using a **fresh** output directory. The explicit fetch command downloads the eight [YCB models](ycb_suite.json) into `$THEOMNIUSD_WORKDIR/cache/ycb` from the [YCB project](https://ycb-benchmarks.s3.amazonaws.com/index.html) unless the archives already exist. See `sources.json` in the cache for file hashes and attribution.

```bash
source policies/act/env.sh
"$V/python" -B "$ACT_COLLECT/get_ycb.py"
bash data_generation/single_pickup/collect.sh "$THEOMNIUSD_WORKDIR/act-assets.txt"
```

The collector proposes 20 starts per object for the 30 TheOmniUSD and eight YCB objects. The planner tests up to five candidate grasps per start. The simulator records raw motions, replays accepted training candidates from their original commands and renders the three synchronized views. Holdout objects contribute initial geometry for camera checks only. A physical or visual failure cannot enter a training split.

The TheOmniUSD selector needs at least one verified grasp per arm and object, plus a second grasp on at least 20 objects per arm. The YCB selector needs six verified grasps on each training object with each arm. Inspect `audit/` for failed checks if a quota cannot be filled. Record any change of asset list or candidate generation as a new dataset version.

## Restore an existing run

Set `ACT_PICKUP` to the root of the restored single-object export, defaulting to `$THEOMNIUSD_WORKDIR/outputs/single_pickup`. The following are paths inside that directory.

| File | Contents |
| --- | --- |
| `target_train.json`, `target_dev.json`, `selected.json` | Ordered lists of 40, 8 and 100 episode stems |
| `target_reserve.json` | Remaining expert-qualified YCB poses, 31 in the report |
| `plan/{target,test}_0_0_0.json` | Two 80-case manifests, each with four YCB identities |
| `plan/<stem>.npz` | Scene and command records for the simulator |
| `audit/{raw,replay,video}_<stem>.json` | Acceptance and integrity receipts |
| `actions/<stem>.parquet` and `actions/<stem>.parquet.actions.npy` | Frame-indexed state/action and replay commands |
| `rgb_cache/<stem>-{0,1,2}.npy` | High, left wrist, right wrist RGB at 25 Hz, uint8, 192 × 256 |
| `ycb_inventory.jsonl`, `ledgers/ycb_{bounds,initial}.json` | Resolved local YCB paths and offline camera references |

Restore the YCB USDs and update their absolute inventory paths if moving the archive. Continue with [ACT training](../../policies/act/README.md).

Adapted from the pickup pipeline and `phase5/pi05/design.py` at revision `dee992a`.
