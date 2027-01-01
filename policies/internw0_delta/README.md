# InternW0-Δ · X5 random stacking

Figure 7(c) starts from InternW0-Δ Base at step 10,000. The shared adaptation S uses 360 updates on six RoboDojo tasks. Each continuation takes 3,600 updates of 16 windows, with a new AdamW optimizer and matched noise. The recipe updates the video, action and proprioception backbone while using frozen language and vision features. A separate RoboDojo release checkpoint at step 9,090 is the comparison P.

## Inspect the experiment without weights

From the repository root, with Python 3.11:

```bash
python3 -B policies/internw0_delta/run.py budget
python3 -B policies/internw0_delta/run.py verify
```

The first command computes sampling counts. The second reconstructs the order of all 178,560 window positions in S, A, B and C and checks their SHA-256 digests against the archived plans. It needs only the compact task sequence and digests in `recipe.json`. This verifies the sampler independently of the image and action tensors. Rows can reuse a layout, episode or window. The percentages concern **post-adaptation training windows**.

| Stage | Official stack | Other official | Synthetic stack | Synthetic pickup |
|---|---:|---:|---:|---:|
| S · shared | 2,160 | 3,600 | 0 | 0 |
| A · control | 28,800 | 28,800 | 0 | 0 |
| B · 10% | 26,896 | 24,944 | 1,904 | 3,856 |
| C · 25% | 24,040 | 19,160 | 4,760 | 9,640 |

The frozen input pools contain 5,760 official windows (540 training episodes), 4,733 synthetic stacking windows and 9,626 pickup windows. The stack pool covers 14 sources and 265 layout seeds. The [initial paired bowl collection](../../data_generation/stack_bowls/README.md) accounts for 1,664 windows. Other sources include corrections, decisions to continue or return home, and expert takeovers. The pickup pool excludes 384 diagnostic trajectories from the X5 10K pool and adds 10 trajectories from five newly collected tables.

## Evaluate existing weights

The [XPolicyLab evaluation route](../../evaluation/robodojo/internw0_delta/README.md) loads P or a recovered A/B/C checkpoint directly. It needs the public inference inputs, plus simulator assets for a closed loop. It can run without the training feature banks or the training YAML. See [recovery evidence](../../results/internw0_delta/README.md) for the checks performed.

## External inputs for training and cached-window inference

The original generation and evaluation workspace was separate from the code repository. The sampling and [score checks](../../evaluation/robodojo/internw0_delta/README.md) run with the standard library. **Training and inference need external inputs.** Keep paths absolute, with writable outputs outside the checkout. Use a trusted [InternW0-Δ checkout at 813b1d2](https://github.com/InternRobotics/InternW0-Delta/tree/813b1d227908220804401e6b20ea577cd1eacd06) and its dependencies including CUDA PyTorch, NumPy, Hydra and OmegaConf. The official dataset revision is `7289160159f99f9a65d3dc56921b053e14676326`.

```text
THEOMNIUSD_WORKDIR/
  InternW0-Delta/                  upstream src/wam and assets/stats/robodojo.json
  checkpoints/pretrain.pt         original Base checkpoint, step 10,000
  model.yaml                      trusted resolved experiment config with model section
  outputs/
    intern_bowls/features/         official.pt, text.pt
    intern_retention/features/     A.pt, dev.pt, text.pt
    iw_full/
      official/                    windows.json, validated.json, extra0.pt through extra3.pt
      omni/                        rows.json, inventory.json
      pickup/                      train.jsonl, prepare.json, text.pt, text.json, parts/
```

Restore the feature banks and text tensors at the paths recorded in `omni/inventory.json` relative to `outputs/`. The pickup parts consist of numbered `sNNNN.pt` shards and matching JSON receipts. Set `INTERNW0_ROOT` or `WAM_PRETRAIN_CHECKPOINT` to override the two corresponding locations. The upstream runtime also requires the frozen encoders referenced by the original model configuration.

## Use the restored inputs

The external launcher's `policy._config()` helper and `start.sh` were absent from the source snapshot. This local CLI accepts the exported, resolved configuration and runs the trainer directly. Recover that YAML or the original configuration builder and the matching feature caches before attempting training. The archived `IW-full-final.zip` contains all six manifests. The optional restoration command checks each digest and writes only those six files, leaving existing files with different content untouched. No private archive is included in this package. Raw rollouts alone cannot reproduce the cached-feature training input.

```bash
# Set THEOMNIUSD_WORKDIR first. Keep Python assertions enabled.
IW=policies/internw0_delta/run.py
# Skip this step if the six input manifests are already in place.
python3 -B "$IW" restore-manifests "$THEOMNIUSD_WORKDIR/IW-full-final.zip"
python3 -B "$IW" schedule
# Restrict CUDA_VISIBLE_DEVICES to the four devices assigned to this process.
python3 -B "$IW" train S --config "$THEOMNIUSD_WORKDIR/model.yaml"
# Repeat for A and B if needed. All three read S/final.pt independently.
python3 -B "$IW" train C --config "$THEOMNIUSD_WORKDIR/model.yaml"
python3 -B "$IW" infer --config "$THEOMNIUSD_WORKDIR/model.yaml" \
  --checkpoint "$THEOMNIUSD_WORKDIR/outputs/iw_full/runs/C/final.pt" --index 2160
```

The scheduler writes `outputs/iw_full/plans/`. Training enforces the historical schedule digest and the recorded Base weight digest. Use the matching metadata in its original byte representation. One process partitions 30 blocks across four GPUs as 7/8/8/7. A full checkpoint is written under `outputs/iw_full/runs/<stage>/`. Long runs can save a midpoint recovery state. This release keeps those files after completion.

Inference consumes one official development window (local indices 2160–2219), strips future video frames and action labels, and decodes 32 × 14 absolute joint and gripper targets. The dedicated [closed-loop score utility](../../evaluation/robodojo/internw0_delta/README.md) works on real episode records. Success cannot be inferred from the action-prediction output.

The scripts were adapted from the local training code under `experiments/wam/local_internw0` at revision `dee992a8db1e969e1ce2ae0071242341c517a7c9`. Upstream source code, models, custom feature banks and datasets are separate. This package has not been used to repeat training or the full 130-episode evaluation.
