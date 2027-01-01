# General Pickup with π0.5

This is the local RoboDojo evaluation path for Figure 7(a). It uses XPolicyLab over a loopback WebSocket and the native General Pickup success flag. It does not submit scores to an external leaderboard.

## Environment

Run from the repository root in the [π0.5 policy environment](../../../policies/pi05/README.md). Source `common/env.sh` and export the policy overlay. The historical evaluator used Python 3.11, Isaac Sim 5.1.0.0, Isaac Lab 0.54.3, PyTorch 2.7.0 with CUDA 12.8 and NumPy 1.26.0. Prepare a simulator interpreter at `$SIMPY`, an RTX-capable renderer and these upstream revisions.

| Location | Pinned dependency |
|---|---|
| `$ROBODOJO_ROOT` | [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/d419d611ff7c5541be986c43e63420fa70e792c8) |
| `$ROBODOJO_ROOT/XPolicyLab` | [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab/tree/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e) |
| `$ROBODOJO_ROOT/third_party/IsaacLab` | [Isaac Lab](https://github.com/yuechen0614/IsaacLab/tree/afca7b09d60d8beb9c1cb28b43066499940b969b) |
| `$ROBODOJO_ROOT/third_party/curobo` | [cuRobo](https://github.com/yuechen0614/curobo/tree/d17b54ce32cba095c0b000c4c58777075d11de0e) |
| `$ROBODOJO_ROOT/Assets` | [RoboDojo assets](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/Assets) including ARX X5, the task objects, environment and all 55 candidate General Pickup layouts for each seed |

Check five client, task and reward digests without starting the simulator.

```bash
python3 evaluation/robodojo/pi05/client.py --check "$ROBODOJO_ROOT"
```

## Run one policy

```bash
export PYTHONPATH="$BASE/cache/pi05/deps:$PYTHONPATH"
for seed in 0 1 2; do
    "$V/python" evaluation/robodojo/pi05/evaluate.py mixed5340_s8121 --seed "$seed"
done
```

The run name selects the training recipe and training seed. The separate `--seed` selects the evaluation layouts and diffusion noise. The default adapter is `$BASE/outputs/pi05/<run>/iter_02000.safetensors`. Pass `--checkpoint` for a historical file with the matching digest in [orders.json](../../../results/recipes/orders.json), or an adapter produced by this release's trainer. The receipt marks whether the historical hash matched.

The policy uses the first visible CUDA device. The simulator defaults to device 0. To use a second GPU, expose both devices and add `--device 1`. The simulator child sees just the selected device as `cuda:0` for the camera buffers. The script starts a local policy server and the simulator client, disables video recording, checks the result and prints the native `_result.json` path. Each run has its own ID under `$ROBODOJO_ROOT/eval_result`. Keep the adjacent `pi05_receipt.json` for layout and adapter digests. Each prediction uses three views, the current joint observation and that environment's instruction. The server takes ten denoising steps and executes the first ten actions of each 50-step prediction. The simulator uses ten environments and a 200-step cap.

## Check matched scores

```bash
python3 evaluation/robodojo/pi05/score.py "$control_result" --compare "$mixed_result"
```

Supply paths to two native files produced by the command above. Use the same training and evaluation seeds. The script checks the training and evaluation seeds, common adapter digest, 50 scored layout IDs and their digests because RoboDojo can substitute backup layouts. Receipts for retrained policies must include the common adapter SHA-256. For the archived adapters, the exact checkpoint digest also identifies the common parent. Keep all trials. Three training seeds and three evaluation seeds give 450 outcomes per condition across 150 reused layouts. Run `python3 scripts/verify_policy_results.py` to recompute the archived score tables without simulation.

The portable launcher omits the original multi-server scheduling and GPU reservation system. The official simulator, external assets, policy weights and hardware are required for new rollouts. A source digest check alone does not verify the simulator installation.
