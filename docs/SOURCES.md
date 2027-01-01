# Source and distribution notes

The policy pipelines were curated from `TheOmniUSD-PhysicalIntelligence` at `dee992a8db1e969e1ce2ae0071242341c517a7c9`. The updated Figure 8 uses the December 31, 2026 report snapshot and the autonomous-v4 experiment. The package omits internal host orchestration, publishing helpers, unrelated policy pilots, the community leaderboard and demonstration-only scenes.

| Current location | Research source or evidence |
|---|---|
| `common/`, `data_generation/named_pickup/` | `embodied/phase4/pickup`, X5 kinematics and serialization from `embodied/phase4/stack_bowls/pilot`, six metadata files from `collect/x5`, including the shared 736-entry snapshot inventory and 68 named-pickup targets |
| `data_generation/single_pickup/`, `policies/act/`, `evaluation/ycb/` | Single-object pipeline, `act_ycb/v2` and `replicate`. New acquisition filtering differs from the historical selection. The separate retest uses recovered weights and a newly recorded evaluation panel |
| `policies/pi05/`, `evaluation/robodojo/pi05/` | Six-task and paired π0.5 recipes, XPolicyLab integration and score analysis |
| `data_generation/stack_bowls/`, `policies/internw0_delta/`, `evaluation/robodojo/internw0_delta/` | Local InternW0-Δ adaptation, immutable training plans and archived local scores. A reconstructed XPolicyLab adapter, seed checks and a separate P development run document recovery |
| `agents/`, `data_generation/microwave/`, `evaluation/microwave/` | Autonomous-v4 reconstruction from a separate 42-episode Isaac Sim run. Includes adapted interfaces, the exact grader, rescorable measurements and two unedited practice notes. |
| `results/`, `scripts/` | Frozen score grids, sampling manifests, dataset readers, report-only extracts and checksum tools |

## Microwave reconstruction

The [frozen schedule](../results/microwave/autonomous/plan.json) describes the new run. The [input inventory](../configs/microwave.json) pins the sampled USD files. The [agent interfaces](../evaluation/microwave/sim/backend/README.md) depend on external upstream packages. This release keeps the scoring inputs and entry-point metadata. Full scenes, camera images, raw agent responses, credentials and SDK packages stay outside Git. The SHA-256 checks in the [exporter](../evaluation/microwave/export_autonomous.py) bind it to the archived run. New trials use [the live collection workflow](../data_generation/microwave/README.md).

## Distribution status

The two action sequences in the [interface replay](../evaluation/microwave/README.md) contain recorded robot targets. Session text and reasoning are omitted. The unedited practice notes are a separate input to the paired evaluation.

The [Apache License, Version 2.0](../LICENSE) applies to the project's original application source code, including collection, training, inference and evaluation scripts. See [NOTICE](../NOTICE) for third-party attribution.

TheOpenReality plans a separate public release of [TheOmniUSD assets](https://omniusd.theopenreality.com/). The [ModelScope dataset](https://modelscope.cn/datasets/TheOpenReality/TheOmniUSD-100k) lists [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The four microwave packages used in Figure 8 carry that same license in their packaging metadata. It permits sharing unadapted material for noncommercial purposes with attribution and the required notices. Commercial use and sharing adapted versions require separate permission unless an exception applies. Check the license and third-party notices accompanying each package.

The [experiment inventories](SETUP.md#theomniusd-assets) reference the separate library. The source archive contains no USD assets. The X5 training dataset is outside this release. [Model weights](WEIGHTS.md) have separate distribution terms.

The only vendored dependency intended for this collection path is the [RoboTwin finite-pose checker](../data_generation/named_pickup/paired_v2/third_party/robotwin/README.md), provided with its [MIT license](../data_generation/named_pickup/paired_v2/third_party/robotwin/LICENSE). Other upstream dependencies are referenced by the setup and module instructions. Obtain those resources from their maintainers under their respective terms. The X5 robot description and meshes are external. The asset library, benchmark, model weights and API access are also separate.

Checksums identify specific inputs and outputs. They do not grant access or permission to redistribute them. Keep credentials, restricted RoboDojo layouts, unredacted responses and internal archives outside the release tree.
