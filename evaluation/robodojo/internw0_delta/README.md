# Figure 7(c) · InternW0-Δ on random bowl stacking

The local RoboDojo task `stack_bowls_random` uses an ARX X5, joint control and three cameras. Each policy predicts 32 actions in 10 denoising steps. The client executes up to 10 actions before replanning and sends observations at every control step. Native `details.success` requires a valid stack, bowl orientations and both arms back at their starting positions. The limit is 800 steps. Timeouts count as failures.

| Historical batch | Evaluation seed | P · released task model | A · official | B · 10% | C · 25% |
|---|---:|---:|---:|---:|---:|
| Main | 2026122422 | 8/25 | 0/25 | 11/25 | 12/25 |
| Fresh layouts, same weights | 2026122501 | 3/10 | 0/10 | — | 3/10 |

[Paired outcomes](paired.csv) cover 130 trials on 35 layouts. B was omitted from the repeat. C and P tied on the repeat. The main batch used five scene resets and one training seed. The percentages describe [post-adaptation training windows](../../../policies/internw0_delta/README.md). The online leaderboard uses separate measurements.

## Offline checks

From the repository root, Python 3.11 suffices for the first three commands. The optional original archive checks require local access to the exact ZIP. The static replay check additionally requires NumPy.

```bash
IW=evaluation/robodojo/internw0_delta
python3 -B "$IW/score.py" verify
python3 -B "$IW/evaluate.py" verify
python3 -B scripts/verify_iw_recovery.py

ARCHIVE="$THEOMNIUSD_WORKDIR/IW-full-final.zip"
python3 -B "$IW/score.py" verify --archive "$ARCHIVE"
python3 -B "$IW/evaluate.py" verify --archive "$ARCHIVE"
```

The scorer checks the reduced table against [evidence.json](evidence.json). With the archive it also checks native results, checkpoint identities and paired CSVs under `eval/runs/full`, `night/eval_extra/runs/w1` and their review folders. The second utility reconstructs the 40 initial diffusion seeds, including the five development layouts. With the archive it compares each initial seed and 79 stored probes per arm. These commands perform no model inference.

## Prepare live inference

Follow [workspace setup](../../../docs/SETUP.md) and the [RoboDojo dependency table](../pi05/README.md). Set `ROBODOJO_ROOT` to the checkout containing `XPolicyLab/policy/InternW0_delta`, its `wam_runtime` and the X5 environment configuration. Use a policy interpreter with XPolicyLab's InternW0_delta evaluation dependencies, CUDA PyTorch, torchvision, Transformers, OmegaConf, PyYAML, OpenCV, NumPy, msgpack, msgpack-numpy and a recent websockets with `websockets.asyncio`. The detection and loading checks use the source and configuration hashes in [protocol.json](protocol.json). For simulation, set `SIMPY` to the separate Isaac Sim interpreter and provide FFmpeg, X5, the task assets and an RTX renderer. Choose `--sim-device` by its index in the parent process’s visible CUDA list. The simulator child sees only that device as `cuda:0`, including its tiled camera buffers. For example, with `CUDA_VISIBLE_DEVICES=2,3,0` use `--text-device 1 --sim-device 2` for the model on GPU 2, text encoder on GPU 3 and simulator on GPU 0. Use fresh output directories outside Git.

```bash
source common/env.sh
IW=evaluation/robodojo/internw0_delta
ROOT="$THEOMNIUSD_WORKDIR/iw"
OUT="$THEOMNIUSD_WORKDIR/outputs/iw_eval"
# Run python3 in the policy environment. Add --fetch to obtain missing public files.
python3 -B scripts/prepare_iw_inputs.py --root "$ROOT"
python3 -B "$IW/evaluate.py" inspect --root "$ROOT" --arm P
python3 -B "$IW/evaluate.py" fixture --root "$ROOT" --arm P --out "$OUT/fixture_P"
```

[Public input revisions](../../../configs/iw_inputs.json) pin `checkpoints/robodojo.pt` at step 9,090, the original `robodojo.json` normalization file and both auxiliary directories under `assets/`. XPolicyLab's bundled stats have a different file digest. For A, B or C supply the step-3,600 file at `checkpoints/<arm>/final.pt`. If you already have an authorized offline backup, use `python3 -B scripts/restore_iw_weights.py --weights "$ROOT/checkpoints" --snapshot "$SNAPSHOT"`. Options `--weights`, `--checkpoint`, `--stats` and `--assets` change paths while retaining all digest checks. No private checkpoint or evaluation archive is distributed here.

The main model uses the first visible CUDA device. To split inference across two devices, append `--text-device 1` to place the frozen UMT5 encoder on the second visible device. This changes placement in memory for the current process. The checkout stays intact. Each load verifies the X5 action slots and all 1,660 trained tensors after conversion to the model dtype.

`fixture` sends a synthetic observation through an XPolicyLab loopback WebSocket. To use your own frame, add `--fixture frame.npz` with three uint8 RGB arrays `high`, `left_wrist`, `right_wrist` of shape 480 × 640 × 3, a 14-value `state` (six joints, one gripper per arm, left first), and scalar string `task` equal to `Stack the three bowls together.` The command checks that 10 × 14 returned controls equal the first ten rows of the 32 × 14 prediction after clipping both grippers to [0, 1]. It writes `fixture.json` and `policy/` logs. This checks one model decision only. For an external XPolicyLab client use `serve` in place of `fixture`, with optional `--port`. It prints a loopback URL and expects two resets per group, then batched observations and action requests in active slot order.

## Run the simulator

Choose layouts from either a normal RoboDojo directory or the exact historical ZIP. The first example uses the first five numbered `stack_bowls_random_<id>.json` files starting at 0. The phase determines the number of scenes and the paired diffusion seed. The local folder determines the actual scenes. Use the same folder for every arm in a comparison.

```bash
SCENES="$ROBODOJO_ROOT/Assets/Eval_Layout/RoboDojo/arx_x5/0"
python3 -B "$IW/evaluate.py" layouts --phase dev --layouts "$SCENES" --out "$OUT/check"
# Set SIM_DEVICE to the visible CUDA index allocated to Isaac Sim.
python3 -Bu "$IW/evaluate.py" run --phase dev --arm P --root "$ROOT" \
  --layouts "$SCENES" --sim-device "$SIM_DEVICE" --out "$OUT/local_dev_P"
python3 -B "$IW/audit.py" "$OUT/local_dev_P" --videos

# With the original archive and asset version 2026.12.01
python3 -Bu "$IW/evaluate.py" run --phase dev --arm P --root "$ROOT" \
  --archive "$ARCHIVE" --sim-device "$SIM_DEVICE" --out "$OUT/archive_dev_P"
python3 -B "$IW/audit.py" "$OUT/archive_dev_P" --archive "$ARCHIVE" --videos
```

`layouts` stages scenes without loading a model. `run` stages them again in its own directory, starts the server and native client, and audits the results. Each output contains a separate `dojo/` tree with links to the original code and assets, a layout digest manifest, `sim.log`, the observed slot order, policy traces, sampled RGB frames, `native/_result.json` and `audit.json`. Keep raw runs private. The audit rejects skipped or reordered scenes, unexpected noise, malformed action chunks, state or sampled frame discrepancies and simulator errors. The optional video check decodes the first and last frames of each view, compares lengths and writes `comparison.csv` once. Historical comparisons require the archive and include the first RGB checksum comparison.

The five development layouts (seed 2026122423) support P, A and C. For a full independent comparison repeat `run` with `--phase main` for P, A, B, C and `--phase repeat` for P, A, C. Supply 25 and 10 scenes respectively. Keep outputs in the matching directories below.

```bash
python3 -B "$IW/combine.py" main "$OUT/main_scores" "$OUT"/main_{P,A,B,C}
python3 -B "$IW/combine.py" repeat "$OUT/repeat_scores" "$OUT"/repeat_{P,A,C}
python3 -B "$IW/score.py" main "$OUT/main_scores"
python3 -B "$IW/score.py" repeat "$OUT/repeat_scores"
```

Combining checks run digests and identical layout manifests, emits each `<arm>/stack_bowls_random/{run.json,official.json}` and invokes the original scorer. The last two commands also accept existing directories in that format. Scoring standalone native files checks IDs, task, seed and denominators. It cannot establish which observations, weights or noise generated them.

## Reconstruction scope

The original deployment code is missing. [Historical file digests](runtime.sha256) identify the earlier implementation. This release reconstructs its protocol around XPolicyLab's `InternW0_delta`. The [recovery records](../../../results/internw0_delta/recovery.json) cover single-frame predictions for A, B and C and an independent P development run (1/5, 364 decisions, 3,640 controls). All five development outcomes agreed with the original records, though initial RGB checksums differed. The portable C fixture also matched the recovered 32 × 14 prediction exactly on the same X5 frame and noise using two GPUs. The 130 historical trials were not rerun in this recovery. Report new trials separately, especially when using local scenes.
