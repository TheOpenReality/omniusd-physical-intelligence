# Autonomous microwave rehearsal

From the repository root, rescore all 188,102 physics ticks with Python 3.11 and the standard library.

```bash
python3 -B evaluation/microwave/verify_autonomous.py
```

Each framework practiced three times on **one M4** and wrote its own memo. Each test used a fresh session. Direct and rehearsal trials shared the same task, appliance and starting placement. Only rehearsal trials received the corresponding framework's verbatim memo. These counts describe nine fixed cases per framework on locally reconstructed layouts.

| Framework | M4 practice (excluded) | Direct | Rehearsal | Failed then passed | Passed then failed |
|---|---:|---:|---:|---:|---:|
| JustRUA | 1/3 | 1/9 | 3/9 | 2 | 0 |
| Open-RUA | 2/3 | 1/9 | 7/9 | 6 | 0 |

The [optional control replays](../../../evaluation/microwave/README.md) use the two files in [actions](actions/). They contain actuator targets for A02 and A05 with neutral descriptions. These fixtures are independent of the scoring exporter. Treat the two practice notes as model-produced text. For example, Open-RUA describes three ovens although all three practices used one M4.

## Inspect a trial

Join [plan.json](plan.json) and [trials.csv](trials.csv) on `channel`. For example, [A19](scores/A19.json) pairs with [A13](scores/A13.json). Each `traces/<channel>.csv.xz` contains 14 CSV rows. Each row starts with the signal name followed by one value per 120 Hz tick, including the initial state. Flags use 0 and 1. Decimal values preserve full precision. `csv_sha256` covers the decompressed bytes.

The [frozen grader](../../../evaluation/microwave/grader.py) uses timer activation on M2 and a start button elsewhere. The verifier compares every score field, the six [practice feedback records](memory/), memo hashes, first scoring samples and archived reset hashes. Matching resets do not guarantee identical rendered images.

## Rebuild the evidence

With access to the original autonomous-v4 archive, choose a new destination directory.

```bash
python3 -B evaluation/microwave/export_autonomous.py "$SOURCE" "$DEST"
python3 -B evaluation/microwave/verify_autonomous.py "$DEST"
```

The exporter checks the source manifest, initial prompts, full traces and scores. It recomputes each reset hash from the layout, complete first tick, initial sensors and scene digest. Recomputing `trace_sha256` and `reset_sha256` requires the original archive. The public files retain only the measured signals needed for grading.
