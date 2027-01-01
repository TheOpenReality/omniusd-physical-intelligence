# ACT on single-object pickup

Figure 7(b) measures transfer from 100 TheOmniUSD demonstrations to YCB grasping. Both policies control a dual-arm ARX X5 robot. ACT receives three RGB images and a 14-value robot state. There is no language input.

For the **independent retest**, follow [the evaluation instructions](../../evaluation/ycb/README.md). The offline count check needs only Python 3.11. A new closed-loop measurement uses the six selected weights, shared statistics and public YCB models. Skip training and demonstration collection for that path.

## Prepare training inputs

Run from the repository root in Bash with Python 3.11. Install the [collection dependencies](../../requirements/collection.txt) in the VLA environment, including LeRobot ACT, PyTorch, safetensors, SciPy, PyArrow and PyAV. Provide an Isaac Sim environment separately for collection and rollouts. Set `THEOMNIUSD_WORKDIR` to a short absolute path on a disk with room for uncompressed RGB caches.

```bash
source policies/act/env.sh
"$V/python" -B "$AC/data_act.py"
```

Run the second line **after** restoring or [collecting the single-object data](../../data_generation/single_pickup/README.md). The default input is `$THEOMNIUSD_WORKDIR/outputs/single_pickup`. Set `ACT_PICKUP` before sourcing to change it. The default output is `$THEOMNIUSD_WORKDIR/outputs/act`. Use a fresh `ACT_OUTPUT` for a different run.

The reader checks independent replay, video and action records, split identities and arm coverage. It fits state and action normalization on the 40 YCB training episodes only. Each action chunk contains 50 targets starting at the observation frame. A mask excludes positions beyond the end of the episode.

## Train a matched pair

Place torchvision's original `resnet18-f37072fd.pth` at `$TORCH_HOME/hub/checkpoints/`. The model checks its SHA-256 against `PRETRAIN_HASH` in [model_act.py](model_act.py). Set `GPU_ID` before sourcing for a different GPU. Run the branches sequentially on one GPU.

```bash
for seed in 8121 8123 8125; do
    for action in prepare repeat omni100 select; do
        "$V/python" -Bu "$AC/train.py" "$action" "$seed" || break 2
    done
done
```

| Branch | First 10,000 updates | Last 10,000 updates |
| --- | --- | --- |
| repeat | 40 YCB demonstrations | Same 40 YCB demonstrations |
| omni100 | 100 demonstrations from 30 TheOmniUSD assets | Same 40 YCB demonstrations |

Both branches start from the same initialization within each seed. Each uses a batch of 16, with 10 uniformly scheduled positions, three near startup and three near closing. Both reset AdamW at the stage boundary and replay the same second-stage frame order. The trainer preloads the current split's RGB into host RAM. At 192 × 256, each triple takes 442,368 bytes.

The checkpoints are under `$AO/runs/<seed>/<branch>/`. The `select` step uses the minimum average development score of the two branches across steps 12k, 14k, 16k, 18k and 20k. It weights the two gripper channels and 12 arm joints as two equal groups and averages across eight development trajectories. It chooses the earliest step in a tie. Use the resulting `selected.safetensors` from both branches for [closed-loop evaluation](../../evaluation/ycb/README.md). The evaluation runner invokes [serve_act.py](serve_act.py) locally.

## Reproduction scope

The reported steps were 18,000, 18,000 and 16,000 for the three seeds in order. This implementation computes selection from new development scores. The selected weights and normalization file are indexed in [selected.csv](../../results/act/selected.csv) and require separate access. The original training split, reserve membership and Figure 7(b) episode traces are unavailable here. The 10K language-conditioned trajectories and the fixed-step ACT volume study belong to other experiments.

Source revision `dee992a`, adapted from `embodied/phase5/act_ycb/{data_act.py,model_act.py,serve_act.py,v2/train_v2.py,replicate/train_replica.py}`. This version shares a seed-parameterized recipe and freezes new local manifests. Historical source hashes and server scheduling are excluded.

## Single-observation inference with archived weights

With authorized access to the [indexed files](../../results/act/selected.csv), set `archive` to the root containing `outputs/act_ycb`. Supply `observation.npz` with a state array `state` of shape `(14,)` and uint8 array `rgb` of shape `(3, 192, 256, 3)` in high / left wrist / right wrist order. This entry point reads an image and state directly, without the original training data or scene archive. It still requires the policy Python environment.

```bash
source policies/act/env.sh
python3 scripts/verify_report.py --act-archive "$archive"
"$V/python" policies/act/predict.py --archive "$archive" --seed 8121 --arm omni100 \
  --observation observation.npz --out actions.npy --device cpu
```

The output is one 50 × 14 chunk. The LeRobot configuration records `n_action_steps=10`. The [rollout controller](../../evaluation/ycb/rollout.py) requests the entire chunk, blends overlapping predictions and queries again every **20** control steps in both evaluation commands. Its ten-step warmup limits joint motion. A single prediction carries no task-success label.
