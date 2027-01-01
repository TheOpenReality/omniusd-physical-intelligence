# Model weights

The team plans to make the trained weights below available separately from the application code. This checkout provides checksums and verification commands. It contains no weight files. A public model repository has not yet been announced. The [Apache license for the application code](../LICENSE) does not specify model terms.

| Family | Planned files | Provenance and use |
|---|---|---|
| π0.5 | [22 LoRA adapters](../results/recipes/adapters.csv) | One common adapter and seven continuation recipes for three seeds. Use the [pinned π0.5 Base](https://huggingface.co/lerobot/pi05_base/blob/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0/README.md) separately. Its model card lists Gemma. Check the [Gemma terms](https://ai.google.dev/gemma/terms) for use and redistribution of model derivatives. See [training](../policies/pi05/README.md) and [evaluation](../evaluation/robodojo/pi05/README.md). |
| ACT | [6 selected policies](../results/act/selected.csv) and one shared normalization file | Three pairs selected on development data. Each evaluation uses the shared statistics. See the [training implementation](../policies/act/README.md) and [YCB retest](../evaluation/ycb/README.md). The training setup uses LeRobot and a pretrained ResNet-18 backbone. |
| InternW0-Δ | [A, B and C](../evaluation/robodojo/internw0_delta/evidence.json) | Step-3,600 continuations of the [Base checkpoint](https://huggingface.co/InternRobotics/InternW0-Delta-Base). Its model card lists Apache-2.0. P is a separate [upstream task checkpoint](https://huggingface.co/InternRobotics/InternW0-Delta-RoboDojo). Obtain P and the [auxiliary inputs](../configs/iw_inputs.json) from their respective providers. See [live evaluation](../evaluation/robodojo/internw0_delta/README.md). |

JustRUA and Open-RUA used practice notes with frozen policies. There are no project-trained microwave weights. Obtain the [frameworks and depth model](../evaluation/microwave/sim/backend/README.md) separately.

## Verify a local copy

Run from the checkout root with Python 3.11. The first command prints a CSV with relative paths and SHA-256 digests. Each verification command reads the files of one model family at those exact paths. No download, upload or deserialization occurs.

```bash
python3 -B scripts/weight_manifest.py
python3 -B scripts/weight_manifest.py --family pi05 --verify "$PI05_ROOT"
python3 -B scripts/weight_manifest.py --family act --verify "$ACT_ROOT_DIR"
python3 -B scripts/weight_manifest.py --family internw0_delta --verify "$IW_ROOT"
```

The first two directories contain `outputs/` and the last contains `checkpoints/`. The three families total 31 weight files. The additional ACT normalization file brings the index to 32 entries. A matching digest verifies identity only. Refer to the license, notices and model card accompanying each weight distribution for its permitted uses.

[TheOmniUSD](SETUP.md#theomniusd-assets) is planned for separate public distribution under its asset terms. Simulation scenes, X5 training trajectories and third-party base models also fall outside the weight manifest.
