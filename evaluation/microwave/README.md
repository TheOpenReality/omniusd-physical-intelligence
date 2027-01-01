# Microwave task scoring

## Rescore the autonomous experiment

Run from the repository root using Python 3.11 and its standard library.

```bash
python3 -B evaluation/microwave/verify_autonomous.py
```

The [verifier](verify_autonomous.py) reads the measured signals, checks assignments, note hashes and matched resets, then recomputes each [physical verdict](grader.py). It reports six practices separately and compares 18 direct/assisted pairs. See [the public trace format](../../results/microwave/autonomous/README.md) and [the collection instructions](../../data_generation/microwave/README.md).

## Success criteria

The two groups share the same physical criteria. At 120 Hz, the evaluator requires a closed initial state followed by these ordered events.

1. Open the door to at least 80% of travel. After that, both fingers of one gripper must contact the food. Lift it at least 20 mm above both its initial and grasp heights.
2. Release onto the support. Keep the door open throughout the first 250 ms stability window. Close to at most 5% travel, then keep it closed.
3. Set the timer. M2 starts on a 20° timer turn. M1 and M3 require a 20° dial turn followed by at least 1.5 mm of Start travel. Practice M4 uses Time Plus and Start.
4. Leave at least 250 ms after activation. Check the 250 ms starting at first release and the final 250 ms. Each window has 31 samples including the endpoints. Every sample needs support, no simultaneous two-finger contact, horizontal center-of-mass offset at most 30 mm, height 12–45 mm above the support and speed at most 0.08 m/s.

The evaluator records chassis contact separately. A successful self-report cannot override a failed physics check. For example, in [A23](../../results/microwave/autonomous/scores/A23.json) the food ended near the center, but reached 0.258 m/s during placement. Its matched trial [A17](../../results/microwave/autonomous/scores/A17.json) peaked at 0.021 m/s and passed. The `placement_support` label also covers a return to simultaneous two-finger contact, even when the food stays on the plate.

## Score a fresh run

After [collecting](../../data_generation/microwave/README.md) all A01–A36 trials, regenerate the verdicts from raw measurements and summarize the matched conditions. The collector compares the first physics sample, initial sensors, USD scene, camera configuration, assets and control limits across matched resets. It checks the declared model and reasoning settings across all 36 evaluations. These labels come from the coordinator. Recorded replays and mixed settings are excluded. The collector refuses to overwrite an earlier summary.

```bash
python3 -B data_generation/microwave/collect.py results "$RUA_WORK"
python3 -B evaluation/microwave/score.py --new-run "$RUA_WORK/results.jsonl"
```

## Check the report and source frames

```bash
python3 -B evaluation/microwave/score.py
# Optional, with the report images and original video archive
python3 -B evaluation/microwave/score.py --images "$PAPER/figures/embodied/x5" --replays "$ARCHIVE"
```

[Figure 8](../../results/microwave/frames.csv) illustrates Open-RUA at placement 2. Panel (a) uses practice O02. Panel (b) shows A17, A29 and A05 on three appliances. Panel (c) follows A05 through startup. The scorer reconciles all [18 report pairs](../../results/microwave/pairs.csv) with the 36 individual test verdicts and checks the source trial and time range of every frame. Original videos and PNGs are external.

## Replay two recorded control sequences

After the [asset and dependency setup](../../data_generation/microwave/README.md), the following commands replay saved end-effector targets on M3 placement 2 through the live simulator and both policy adapters. Each channel can run once in this directory. A02 uses JustRUA and A05 uses Open-RUA. The [fixtures](../../results/microwave/autonomous/actions/) retain the action targets and omit session text. The two replays test the code path without querying a model. They are excluded from fresh evaluations. Physics can differ on another software or GPU configuration.

```bash
python3 -B evaluation/microwave/replay.py A02 --out "$THEOMNIUSD_WORKDIR/outputs/replay-check"
python3 -B evaluation/microwave/replay.py A05 --out "$THEOMNIUSD_WORKDIR/outputs/replay-check"
```
