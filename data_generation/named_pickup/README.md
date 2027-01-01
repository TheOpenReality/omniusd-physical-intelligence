# Paired named pickup

Each ten-object layout has two different target instructions. Reset all poses between the two demonstrations. The planner proposes grasps and cuRobo transits, PhysX executes and replays commands, RTX renders three synchronized views, and the exporter writes LeRobot v2.1 and v3.0 data. A pair enters the dataset only after both trajectories pass the contact, motion, camera and readback gates.

## Three different counts

- **4,500 template tables.** The bundled proposal roster describes 9,000 instructions with 68 target assets. It is a source of layouts for new collection.
- **2,670 training tables.** The main Figure 7(a) comparison used 5,340 accepted trajectories covering 731,105 frames.
- **5,000 archived tables.** The [full snapshot](../../scripts/dataset/README.md) has 10,000 trajectories from multiple collection batches. Verification of the original shot order uses the [frozen training roster](../../results/recipes/inventory.csv). A new run produces new samples.

## Offline inspection

Run from the repository root. No simulator required for these commands.

```bash
python3 data_generation/named_pickup/check_roster.py
export THEOMNIUSD_WORKDIR="$HOME/omniusd-runs"
source common/env.sh
python3 data_generation/named_pickup/restore.py
python3 data_generation/named_pickup/restore.py --verify
```

The restore step writes six verified metadata inputs to the workspace. The shared inventory contains 736 historical candidates, including the four Figure 8 appliances. Named pickup uses [68 targets](roster/assets.json). Use a fresh workspace if an earlier inventory is present. Restore refuses to overwrite differing files. The collector reads a local copy of the [matching library revision](../../docs/SETUP.md#theomniusd-assets).

## Collect one pair

Install the [external inputs](../../docs/SETUP.md). The first command below checks all 68 target USDs, their physics layers and the X5 URDF. The second checks desktop textures and robot files.

```bash
python3 data_generation/named_pickup/restore.py --verify --assets
python3 scripts/prepare_x5_robot.py --verify --desktop
export RUN="$THEOMNIUSD_WORKDIR/outputs/demo-20261230"
bash data_generation/named_pickup/paired_v2/run.sh "$RUN" 20261230 3 1 0 2
```

Arguments are a fresh output directory, a positive 32-bit seed, a 1-based template index, the number of consecutive tables (1–500), GPU index and retry waves. Keep the same arguments when resuming an incomplete run. Give independent jobs distinct output directories and disjoint seed/table combinations. The script uses `flock` and a run-local `named9000` symlink for compatibility. `run_dojo.sh` uses the optional Dojo rendering profile.

## Inspect the output

For the single-table example, the reader consumes `$RUN/named9000/dataset2`. Check `$RUN/named9000/checks/final_passed.json` and `$RUN/named9000/dataset2/reader.json` before adding a pair to the training set. Both fingers must hold the target over the last 250 physics steps. The lowest part must lift above 100 mm and bystander centers must remain within 5 mm. Respect the image quality and replay checks even when the grasp looks successful. The [joint reader](../../scripts/dataset/README.md) can add a verified batch without reordering the historical pool.
