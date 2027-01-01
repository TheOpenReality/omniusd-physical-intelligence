# Environments and external inputs

The offline report check needs Python 3.11. For simulation and training, keep a Linux work directory outside the checkout. Use absolute paths. The commands assume Bash.

```bash
export THEOMNIUSD_WORKDIR="$HOME/omniusd-runs"
source common/env.sh
```

The workspace may be anywhere writable. The following directories hold inputs or generated files.

| Default location below the workspace | Contents or override |
|---|---|
| `vla/` | Collection, export and policy interpreter. Set `VLA_ENV` to the full environment path |
| `simenv/` | Isaac Sim and cuRobo interpreter. Set `SIM_ENV` and, if needed, `KIT` |
| `RoboDojo/` | Pinned source checkout with `XPolicyLab`, `third_party` and `Assets`. Override with `ROBODOJO_ROOT` |
| `RoboDojo/Assets/Robots/x5/` | X5 URDF, meshes, USD, config. Override with `X5_ROBOT_DIR` for an existing set |
| `assets/TheOmniUSD-100k/` | USD root with `models/`, including referenced layers and textures. Override with `USDROOT` |
| `datasets/`, `models/` | External demonstrations and base models |
| `cache/`, `outputs/` | Derived data and run artifacts. Keep outside Git |

Set overrides before sourcing. Use a fresh shell when changing environments. Avoid Python optimization flags because the research checks use assertions.

## Choose the lightest environment for the task

- **Order reconstruction** requires NumPy. The reference version is 2.2.6.
- **Dataset reading** uses [requirements/data.txt](../requirements/data.txt). The 10K reader can stream three views from packed archives.
- **Collection and ACT** use [requirements/collection.txt](../requirements/collection.txt). These pins describe the original software versions. They have not been resolved from scratch on a clean host. Check wheel availability for the local Python, PyTorch and CUDA combination. For π0.5 use the additional [policy-specific overlay](../policies/pi05/README.md).
- **Simulation** uses a separate Python 3.11 interpreter. Prepare the [four pinned source trees](../evaluation/robodojo/pi05/README.md) and follow their installation instructions. Reference package lists are [isaac.in](../requirements/isaac.in), [constraints.txt](../requirements/constraints.txt) and [extras.txt](../requirements/extras.txt). Keep simulator NumPy and policy NumPy separate. Isaac Sim 5.1, the listed Isaac Lab and cuRobo source revisions, NVIDIA graphics support, Vulkan, libGL, X11, libXt and FFmpeg are needed for the original X5 pickup path. Set up the simulator's own license and runtime environment before use.
- **InternW0-Δ** uses its [own training environment and external inputs](../policies/internw0_delta/README.md). The CPU schedule checker needs none of them.
- **Microwave** planning and [offline rescoring](../evaluation/microwave/README.md) need only Python 3.11 with the standard `lzma` module. [Live rehearsal](../data_generation/microwave/README.md) requires the simulator, four USD packages, a separate NVIDIA food asset, X5, the two agent checkouts, Depth Pro and an external operator. The oven snapshot differs from the paired pickup snapshot.

## InternW0-Δ evaluation inputs

Use the [observed policy server versions](../requirements/internw0-inference.txt) with the XPolicyLab checkout in the [evaluation guide](../evaluation/robodojo/internw0_delta/README.md). These versions describe the tested environment. They have not been resolved on a fresh host. Keep the policy interpreter separate from Isaac Sim.

```bash
ROOT="$THEOMNIUSD_WORKDIR/iw"
# Omit --fetch to check a local copy of the 15 public inputs (about 31 GB).
python3 -B scripts/prepare_iw_inputs.py --root "$ROOT" --fetch
# Optional A/B/C restoration for holders of the separate backup.
python3 -B scripts/restore_iw_weights.py --weights "$ROOT/checkpoints" --snapshot "$IW_BACKUP"
python3 -B scripts/restore_iw_weights.py --weights "$ROOT/checkpoints"
```

The [input manifest](../configs/iw_inputs.json) includes P, normalization and encoder files. Downloading uses `huggingface_hub`. A/B/C restoration reads `full/c3600/final.pt` and the A/B differences in `patches/` from an authorized local copy. It uses NumPy and the `zstd` executable and writes about 37 GB outside Git. Existing files are verified in place. Skip restoration to evaluate only P, or pass `--arms C` for just C. The [training inputs](../policies/internw0_delta/README.md) are separate.

## X5 model and tabletop

After preparing RoboDojo, the X5 files and the five default desktop textures can be downloaded from the pinned [RoboDojo dataset](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/Assets). The script reads the [robot](../configs/Robots-x5.json) and [texture](../configs/desktop.json) indexes, checks each file and renders the local cuRobo YAML from its template. Omit `--fetch` if the files already exist.

```bash
"$V/python" scripts/prepare_x5_robot.py --fetch --desktop
python3 scripts/prepare_x5_robot.py --verify --desktop
python3 evaluation/robodojo/pi05/client.py --check "$ROBODOJO_ROOT"
```

These commands do not fetch the benchmark's task layouts or policy weights. The optional Dojo appearance requires the full room, stand, HDR and material dependencies specified in [dojo_appearance.py](../data_generation/named_pickup/paired_v2/dojo_appearance.py). Obtain complete referenced files before enabling it.

## TheOmniUSD assets

The team plans to distribute the 3D models separately through the [library site](https://omniusd.theopenreality.com/) and [ModelScope dataset](https://modelscope.cn/datasets/TheOpenReality/TheOmniUSD-100k). The dataset lists [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Check [package terms](SOURCES.md#distribution-status) and the availability of the required revision before starting a new simulation. Anonymous downloads of the historical snapshots have not been verified.

| Experiment | ModelScope revision | Local check |
|---|---|---|
| [Named pickup](../data_generation/named_pickup/README.md) | `2a8e09f3ed56ddcb87d2a71b92709e5f279014e6` | [68 target USDs and their PhysX layers](../data_generation/named_pickup/roster/assets.json) |
| [Microwave](../data_generation/microwave/README.md) | `b776251b21fff2f2f7d79cdae500d6e8b5b4723c` | [Four appliances and referenced USD layers](../configs/microwave.json) |

Set `USDROOT` to the snapshot directory containing `models/` for each experiment. Preserve referenced layers, materials and textures. The NVIDIA food asset and X5 robot come from separate providers. The shared [inventory](../data_generation/named_pickup/roster/inventory.jsonl) describes 736 historical candidates. Its size does not measure final library coverage. The application archive contains metadata and checksums only for these assets. Offline report checks run without downloads.
