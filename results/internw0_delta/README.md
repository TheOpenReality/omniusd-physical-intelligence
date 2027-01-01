# InternW0-Δ · Recovery checks

The [historical comparison](../../evaluation/robodojo/internw0_delta/paired.csv) covers 130 scored episodes. The 25 main layouts each have P, A, B and C, and the ten repeat layouts each have P, A and C. Keep the following checks outside those denominators.

## Recovered policies A, B and C

We rebuilt three step-3,600 checkpoints from a full C checkpoint and two compressed differences. Their SHA-256 values match the [historical evaluation index](../../evaluation/robodojo/internw0_delta/evidence.json). During recovery each policy loaded 1,660 tensors, received the same X5 training observation and noise, predicted 32 × 14 targets and returned 10 × 14 controls. [Recovery receipts](recovery.json) contain input and log digests. A single decision gives no evidence about task success.

The portable C adapter was also checked on the same frame and seed. The 448 predicted values matched the recovery run exactly on this configuration.

## Released task checkpoint P

We ran P at step 9,090 on five separate development layouts. [Per-layout comparison](development.csv) records 364 model decisions and 3,640 executed steps. Only layout 3 succeeded. The five binary results matched the earlier development run, but the first RGB digests differed on all five layouts. Layout 3 took 440 steps versus 429, and layout 1 received 0.15 partial credit versus 0. The comparison uses zero-based IDs.

## Verify these records

Run from the repository root. The first command uses only Python 3.11. The optional second command checks the original recovery logs if you have them.

```bash
python3 -B scripts/verify_iw_recovery.py
python3 -B scripts/verify_iw_recovery.py --fixtures "$ABC_FIXTURES" --dev-result "$P_RESULT"
```

`ABC_FIXTURES` contains A, B and C subdirectories. `P_RESULT` is the recovery run's native `_result.json`. These inputs are separate from the historical ZIP. Use the [evaluation guide](../../evaluation/robodojo/internw0_delta/README.md) for new independent runs.
