# π0.5 on ARX X5

Figure 7(a) uses a shared LoRA trained on six RoboDojo tasks, followed by matched continuations. The six tasks exclude General Pickup. The TheOmniUSD windows add examples of named pickup. The paired effect therefore includes task exposure.

These entry points adapt the training logic of `dojo_common`, `dojo_pair`, `mixed5340`, `repeat5340` and `dec22/pi` from source revision `dee992a`. A single trainer reads the archived sampling orders and replaces the per-machine RGB staging and job queues. The mixed loader decodes X5 videos on demand and can be much slower than the original precomputed cache. New runs produce fresh adapters. Only the index sequences and released numerical results can be checked without the underlying data and GPUs.

## Check the recipe on CPU

Run commands from the repository root with Python 3.11 and NumPy. The historical policy environment used NumPy 2.2.6.

```bash
python3 policies/pi05/train.py mixed5340_s8121 --plan-only
python3 scripts/rebuild_pi05_orders.py
```

The first command reports 2,000 batches of 32 windows, including 32,000 X5 starts. Both commands verify the full schedule set against [the recorded hashes](../../results/recipes/orders.json). Neither command loads images or weights.

## Prerequisites

Set `THEOMNIUSD_WORKDIR` to your own absolute path outside the source tree, then run `source common/env.sh`. In the examples `$V/python` is the policy interpreter. Keep the simulator in a separate environment.

- Use [the pinned RoboDojo dataset revision](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo_lerobot_v21_video). Under `$BASE/datasets/RoboDojo_lerobot_v21_video`, preserve the upstream `meta`, `data` and `videos` directories. Follow the [official training roster](../../results/recipes/official.csv). Tasks 2, 10, 17, 18, 27 and 30 each supply episodes 00–89 for training. The final ten episodes per task stay held out.
- Mixed runs require the [indexed X5 training snapshot](../../results/recipes/inventory.csv) in `$BASE/datasets/X5-10k`. Keep the 10,000 entries in the released order even for the nested 1,400 and 5,340 conditions. The loader reads the tar files or their unpacked videos.
- Place the JSON configuration files and `model.safetensors` from [π0.5 Base](https://huggingface.co/lerobot/pi05_base/tree/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0) under `$BASE/models/pi05_base`. Save the [PaliGemma SentencePiece model](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model) as `$BASE/cache/pi05/paligemma_tokenizer.model`. The loader checks both file digests.
- The historical policy runtime used PyTorch 2.7.0 with CUDA 12.8, LeRobot 0.4.4, PyAV 15.1.0, PyArrow 26.0.1 and the [collection dependencies](../../requirements/collection.txt). It used a separate Transformers overlay with the [XPolicyLab replacements](https://github.com/XPolicyLab/XPolicyLab/tree/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Pi_05/openpi/src/openpi/models_pytorch/transformers_replace/models). Prepare XPolicyLab in `$ROBODOJO_ROOT/XPolicyLab`. The commands below target a new directory in the work area and assume the policy environment already has the transitive dependencies for LeRobot, PEFT and Transformers.

```bash
overlay="$BASE/cache/pi05/deps"
mkdir -p "$BASE/cache/pi05"
"$V/python" -m pip install --no-deps --target "$overlay" \
    transformers==4.53.2 tokenizers==0.21.4 peft==0.17.1 sentencepiece==0.2.1
cp -R "$ROBODOJO_ROOT/XPolicyLab/policy/Pi_05/openpi/src/openpi/models_pytorch/transformers_replace/models/." \
    "$overlay/transformers/models/"
export PYTHONPATH="$overlay:$PYTHONPATH"
"$V/python" -c 'from transformers.models.siglip import check; print(check.check_whether_transformers_replace_is_installed_correctly()); from lerobot.policies.pi05.modeling_pi05 import PI05Policy'
```

The SigLIP check should print `True`. Export this overlay on each new policy shell. Use packages and assets under their own upstream terms.

## Build the official cache

```bash
official="$BASE/datasets/RoboDojo_lerobot_v21_video"
"$V/python" policies/pi05/prepare.py "$official" --metadata-only
"$V/python" policies/pi05/prepare.py "$official"
```

The first command reads 540 training episodes and 316,717 frames. The second writes a new `$BASE/cache/pi05/official` directory with roughly 131 GiB of raw RGB plus actions and states. It reads three 25 Hz videos in high, left wrist, right wrist order. PyAV converts each view to 256 × 192 RGB. The metadata file appears after decoding finishes. A missing file or a partial cache must be resolved before training.

## Train the shared adapter and continuations

The historical jobs used four synchronous workers, rank 16, LoRA alpha 32 and a global batch of 32. The frozen base uses bfloat16. Each input predicts 50 actions with the final action repeated beyond the end of the episode. Supervision includes this padded tail. The common adapter takes 9,898 steps. Each continuation reloads that identical checkpoint and starts a fresh optimizer for 2,000 steps.

```bash
train_pi05() {
    "$V/python" -m torch.distributed.run --standalone --nproc-per-node=4 \
        policies/pi05/train.py "$@"
}
train_pi05 common
for seed in 8121 8123 8125; do
    train_pi05 "official_s$seed"
    train_pi05 "scale1400_s$seed" --x5 "$BASE/datasets/X5-10k"
    train_pi05 "mixed5340_s$seed" --x5 "$BASE/datasets/X5-10k"
done
```

The default output is `$BASE/outputs/pi05/<run>`. Directories must be new. Use `--out` for another destination and `--parent` to identify a nondefault common adapter. Adapter files are written every 500 steps and at the final step. These are inference checkpoints without optimizer state. For a lower-memory microbatch use `--micro 4`. Changing worker count or microbatching can change the result even with identical input order.

The figure uses `official`, `scale1400` and `mixed5340`. The archived `scale10k`, `ratio25`, `ratio75` and `ratio100` continuations are additional conditions. See [RoboDojo inference and scoring](../../evaluation/robodojo/pi05/README.md). No training data, upstream model or pretrained adapter is embedded in this directory.
