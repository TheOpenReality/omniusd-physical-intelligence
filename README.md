# TheOmniUSD · Physical Intelligence

[Project page](https://theopenreality.github.io/TheOmniUSD/#learning) · [Technical report](https://theopenreality.github.io/TheOmniUSD/report/) · [Project repository](https://github.com/TheOpenReality/TheOmniUSD)

This repository accompanies the Physical Intelligence application of *TheOmniUSD: A Comprehensive Dataset of Sim-Ready 3D Assets*. It covers two uses of sim-ready assets. We collect demonstrations for π0.5, ACT and InternW0-Δ. In a separate experiment, JustRUA and Open-RUA use their own experience to operate a different appliance.

## Code, weights and assets

- **Code.** We release our original application code under [Apache-2.0](LICENSE). The [third-party notices](NOTICE) identify code with separate terms.
- **Weights.** We plan to publish [31 project-trained weight files](docs/WEIGHTS.md) separately under the applicable model terms. The manifest is available now.
- **Assets.** We plan to release [TheOmniUSD assets](https://omniusd.theopenreality.com/) separately. [ModelScope](https://modelscope.cn/datasets/TheOpenReality/TheOmniUSD-100k) currently lists [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) for the dataset. See [asset versions and terms](docs/SETUP.md#theomniusd-assets) for the two snapshots used here. The X5 training trajectories remain outside this release.

All offline checks below run without the asset library. The [ACT retest](evaluation/ycb/README.md) uses YCB objects. For the original pickup and microwave simulations, supply the matching USD asset packages locally.

## Verify the evidence on CPU

Run from the repository root with Python 3.11 and its standard library. These commands use the included records and require no simulator, network access or model credentials.

```bash
python3 -B scripts/verify_report.py
python3 -B data_generation/named_pickup/check_roster.py
```

The first command checks the archived policy results, the independent ACT retest, InternW0-Δ recovery records, all 42 microwave trajectories and the Figure 8 pairs. The second checks 4,500 named-pickup collection templates. Add `--orders` to the first command with NumPy installed to verify the π0.5 adaptation and 21 continuation schedules.

## Find the code for a task

| Model or framework | Data collection | Training or inference | Evaluation |
|---|---|---|---|
| π0.5 | [Named pickup](data_generation/named_pickup/README.md) | [Paired continuation training](policies/pi05/README.md) | [RoboDojo General Pickup](evaluation/robodojo/pi05/README.md) |
| ACT | [Single-object grasp](data_generation/single_pickup/README.md) | [Training and selection](policies/act/README.md) | [Unseen YCB objects](evaluation/ycb/README.md) |
| InternW0-Δ | [Bowl stacking](data_generation/stack_bowls/README.md) | [Training and offline prediction](policies/internw0_delta/README.md) | [Live inference and random stacking](evaluation/robodojo/internw0_delta/README.md) |
| JustRUA | [Autonomous practice](data_generation/microwave/README.md) | [X5 policy and estimated depth](agents/justrua/README.md) | [Microwave transfer](evaluation/microwave/README.md) |
| Open-RUA | [Autonomous practice](data_generation/microwave/README.md) | [SDK and X5 adapter](agents/openrua/README.md) | [Microwave transfer](evaluation/microwave/README.md) |

## Figure 8 · Autonomous microwave experiment

Each agent operates the same source microwave three times, receives feedback after each episode and writes its own note. For each framework, nine new sessions receive only the task and nine receive the task plus that note. The two conditions share physical resets, camera calibration and action budgets. The agents receive no parameter updates. The [grader](evaluation/microwave/grader.py) checks the ordered actions and two stability windows at 120 Hz.

| Framework | Direct | With its own note | Pairs improved | Pairs regressed |
|---|---:|---:|---:|---:|
| JustRUA | 1/9 | 3/9 | 2 | 0 |
| Open-RUA | 1/9 | 7/9 | 6 | 0 |

JustRUA improved on two placements of the drop-down model. Open-RUA improved on two placements per model. Each condition ran once per fixed placement. Camera samples and estimated depth varied. These results describe this small paired experiment.

```bash
python3 -B evaluation/microwave/verify_autonomous.py
```

[18 report pairs](results/microwave/pairs.csv) · [Figure 8 frame index](results/microwave/frames.csv) · [Trial evidence](results/microwave/autonomous/README.md) · [Run new trials](data_generation/microwave/README.md) · [Success criteria](evaluation/microwave/README.md)

## Figures 6 and 7 · Policy learning

| Figure | Local comparison | Reference | With TheOmniUSD | Evidence retained |
|---|---|---:|---:|---|
| 6(c), 7(a) | π0.5 · General Pickup | 37/450 | 84/450 | Three seeds on 150 layouts |
| 7(b) | ACT · unseen YCB objects | 2/240 | 23/240 | Report totals and selected checkpoint index |
| 7(c) | InternW0-Δ · random stacking | 0/25 | 12/25 | Matched outcomes. The released task checkpoint scored 8/25 |

For π0.5 the original six tasks excluded General Pickup. At the same mixing rate, the 10,000-trajectory pool scored 75/450. In the repeat stacking batch, mixed and released task checkpoints both succeeded on 3/10 layouts.

### What we recovered

* **ACT.** The six selected policies were evaluated again on 333 matched pairs. On unseen objects the reference succeeded in 1/240 trials and the augmented policy in 13/240. On the same 31 newly sampled familiar-object poses reused across three seeds they succeeded in 5/93 and 18/93. The original reserve list and exact controller limits were unavailable. The [independent retest](evaluation/ycb/README.md) has its own [per-pair results](results/act/retest/pairs.csv). Keep it separate from Figure 7(b).
* **InternW0-Δ.** We recovered three training checkpoints (A, B and C) and verified a single prediction from each. The released task model P succeeded on one of five development layouts in a separate closed-loop run. See the [recovery evidence](results/internw0_delta/README.md) and [live evaluation guide](evaluation/robodojo/internw0_delta/README.md). The 130 main and repeat outcomes above come from the historical archive.

## Access and limits

Training data, simulator assets, model weights and upstream runtimes are separate. We provide a reconstructed InternW0-Δ adapter. A full retraining run still requires the original feature banks and resolved configuration. Original ACT episode logs are unavailable.

[Environment and inputs](docs/SETUP.md) · [Dataset reader](scripts/dataset/README.md) · [Evidence and limitations](results/README.md) · [Sources and distribution](docs/SOURCES.md) · [Citation](CITATION.cff)
