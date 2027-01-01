# Autonomous microwave practice and evaluation

There are two entry points. [Rescore the supplied measurements](../../evaluation/microwave/README.md) on CPU or use this guide to collect **new** episodes. In a new run an external multimodal session operates two simulated X5 arms through a local file interface. The scripts never start a hosted model, request credentials or select actions for it.

## Design

One JustRUA session operates the drop-down M4 three times, keeping its own context. One independent Open-RUA session does the same. Each receives the previous practice verdict, event times and failure labels after the episode closes. After three attempts it writes up to 450 English words of advice. Keep the exact text, including errors. Freeze both notes before starting the 36 evaluations. Use fresh sessions and no test score feedback. In the rehearsal condition the simulator appends the corresponding note to the task. Direct trials receive only the task. Neither framework trains on the task.

| Channel | Sessions | Appliance |
|---|---|---|
| J01–J03 | One JustRUA session across three resets | M4, drop-down reference |
| O01–O03 | One Open-RUA session across three resets | Same M4, same three placements |
| A01–A12 | 12 fresh sessions | M3, drop-down flatbed |
| A13–A24 | 12 fresh sessions | M1, side door |
| A25–A36 | 12 fresh sessions | M2, latched side door |

Each evaluation block covers two frameworks, three placements and two conditions. The [schedule](../../results/microwave/autonomous/plan.json) fixes the food coordinates in metres. Robot bases and appliance mounts are fixed in [the scene builder](../../evaluation/microwave/sim/station.py). An empty `reference_ids` list means no externally scripted demonstration records. The note is tracked separately by its SHA-256.

## Prepare inputs

Use the [simulator setup](../../docs/SETUP.md) and the [agent checkout and dependency list](../../evaluation/microwave/sim/backend/README.md). Use Python 3.11 with Isaac Sim 5.1 and Isaac Lab. The `policy_deps` overlay, when used, is inserted at adapter startup so the separate simulator process can load its native packages first. Use binary wheels compatible with the interpreter. Prepare all required licenses and the local GPU environment in advance.

The [manifest](../../configs/microwave.json) lists the four oven entry points and hashes. Use [TheOpenReality/TheOmniUSD-100k](https://modelscope.cn/datasets/TheOpenReality/TheOmniUSD-100k) revision `b776251b21fff2f2f7d79cdae500d6e8b5b4723c` under `USDROOT`. See [asset terms](../../docs/SOURCES.md#distribution-status). The [offline scoring commands](../../evaluation/microwave/README.md) run without them. The payload is the E01 sweet potato from the NVIDIA Isaac **asset** release 6.2. Preserve all USD layers, textures, materials and referenced files. The checker verifies 28 oven USD files, 15 food USD files and the X5 USD and URDF. Local paths go into the run directory only.

From the repository root, set the following paths in your coordinator shell. The examples assume the default external directory layout. Replace the two operator labels with the actual settings used by your session. Use the same model and reasoning effort for practice and evaluation. The labels record your settings and do not configure a service.

```bash
export THEOMNIUSD_WORKDIR="$HOME/omniusd-runs"
export USDROOT="$THEOMNIUSD_WORKDIR/assets/TheOmniUSD-100k"
export NVIDIA_ASSETS="$THEOMNIUSD_WORKDIR/assets/NVIDIA"
export RUA_WORK="$THEOMNIUSD_WORKDIR/outputs/microwave-01"
export RUA_MODEL="your-operator-model" RUA_EFFORT="your-effort"
source common/env.sh
collect=data_generation/microwave/collect.py
python3 -B data_generation/microwave/plan.py
python3 -B "$collect" init "$RUA_WORK"
python3 -B data_generation/microwave/prepare_assets.py --out "$RUA_WORK/assets.json"
```

To run only the test phase with the two published notes, add `--recorded` to the `init` command in a new run directory. This freezes the archived notes immediately. Skip practice and start at A01. The collector checks the notes against the published copies and checks settings across the 36 new evaluations.

## Run a session

In the coordinator shell start one simulator. This command blocks until the session finishes. Check `$RUA_WORK/logs/J01.log` while Kit warms up.

```bash
bash evaluation/microwave/run.sh J01
```

In a second shell set the same absolute `RUA_WORK`. The coordinator sends the first packet, including the camera images, to the operator. For every response, pass **one** tool action back. See [packet format and polling](../../evaluation/microwave/sim/backend/README.md).

```bash
turn=evaluation/microwave/sim/backend/turn.py
python3 -B "$turn" J01 1 --inline-images
# Write the operator's first JSON action to reply.json outside the checkout.
python3 -B "$turn" J01 1 --action "$RUA_WORK/reply.json" --inline-images
```

The first launch can take several minutes to compile shaders. By default, later episodes on the same GPU reuse the same Kit cache. Set distinct alphanumeric `RUA_KIT_LANE` values to run concurrent simulators in one directory.

The second command returns the next observation or a waiting/closed record. Use the indicated turn number. On a timeout, poll without resubmitting the previous action. Keep the session blind to the run directory, task layout, state, scorer and other sessions. A cancelled or incomplete session needs a separate record. Never replace a completed failure.

After the simulator exits, run the following in the coordinator shell. Forward its JSON output unchanged to the same practice session. Repeat with J02 and J03. Use an independent session for O01, O02 and O03.

```bash
python3 -B "$collect" feedback "$RUA_WORK" J01
```

After each third episode, ask that framework's session to summarize what it learned for a different appliance. Save its exact plain text as `$RUA_WORK/memory/JustRUA.txt` or `$RUA_WORK/memory/Open-RUA.txt`. Do not supply a solution or edit its advice. Then freeze the notes and begin the test block.

```bash
python3 -B "$collect" freeze "$RUA_WORK"
bash evaluation/microwave/run.sh A01
```

For fresh notes, `freeze` rescores the six practice traces and checks the feedback sent to each session. It matches both frameworks' initial state and simulator configuration at each M4 placement. It records the practice results and shared settings in `source.json`. Keep the practice files in place. The final summary repeats these checks and requires the same operator labels, camera configuration, robot, food, timing and action budgets throughout the 42 episodes.

Repeat the same two-shell interaction with a fresh session for every channel through A36. Each episode produces `run.json`, `trace.jsonl`, `score.json`, observations and decisions. [Summarize the completed run](../../evaluation/microwave/README.md). The two upstream frameworks use different observation and motion adapters. The paired comparison is within each framework.
