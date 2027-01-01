# Collect paired X5 bowl demonstrations

These scripts produce an initial source of the training windows for [InternW0-Δ](../../policies/internw0_delta/README.md). One layout produces two trajectories, one for each bowl design. Each uses three bowls of the same design. A shared layout seed fixes the positions and starting arm. The collector varies rim grasp angles, pitch, yaw, timing and object scale.

## Preview the plan on CPU

From the repository root, Python 3.11 and NumPy suffice:

```bash
python3 -B data_generation/stack_bowls/collect_batch.py --plan-only
```

This computes the planned split of 52 training and 8 development layouts (104 and 16 attempts before retries). It does not simulate any grasp. Add `--pilot` for an independent four-layout dry run.

## Run with the external scene bundle

The snapshot contains the sampler, motion, rollout, export and label-replay orchestration. Restore the **trusted X5 scene bundle** separately. The complete collector needs NumPy, SciPy, trimesh, MuJoCo, PyArrow, OpenCV and the native renderer's build dependencies. It uses Linux subprocesses. Point `THEOMNIUSD_WORKDIR` at a writable directory outside the source tree.

```text
THEOMNIUSD_WORKDIR/bowl_check/
  bowl_asset_audit.json
  pilot/                  sugar bowl collector and X5 URDF with meshes under x5/
  rice_pilot/             rice bowl collector
  research/adaptive/geometry/
    pilot_90/             derived.json and scaled geometry
    pilot_110/
    rice_pilot_90/
    rice_pilot_110/
```

The external collector directories must contain `source.json`, its geometry outputs, `model.py`, `audit.py`, `clearance.py`, `collect.py`, `export.py`, `render.py`, `render_raster.cpp`, `replay.py`, `robot.py`, `sim.py` and `trajectory.py`. The source assets are `b32/Q2356786/sugar_bowl_cube_foot` and `b84/Q153988/meal_bowl_rice_foot`. A USD file alone does not supply this runtime. The two calibrated collectors and scaled geometry were absent from the training source snapshot. If the original prepared `outputs/intern_bowls/collection/scenes/` is already restored, skip the preparation command.

```bash
python3 -B data_generation/stack_bowls/prepare.py
python3 -B data_generation/stack_bowls/collect_batch.py --pilot --workers 1
python3 -B data_generation/stack_bowls/collect_batch.py --workers 1
```

Use a fresh collection directory. Pilot outputs go under `pilot_v2/`. During execution, each worker compares its seed-derived layout with the scene sampler. A passing demonstration contains 459 frames at 25 Hz. The training label uses the next measured arm state with the original gripper command, yielding 458 actions. The gates include mesh clearance, sustained two-finger contact during transport, replay of the original commands and a separate replay of the labels. Inspect `attempts.jsonl`, `records.json` and successful `self.json` under `outputs/intern_bowls/collection/`. Other intervention and correction sources contribute to the full 4,733-window pool and require the separate training manifests.
