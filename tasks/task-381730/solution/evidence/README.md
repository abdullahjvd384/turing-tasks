# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration.md` | How the tolerances were checked: procedure, estimators, pooled results |
| `calibration_table.md` | Per-dataset error quantiles and pass rates at the tolerances 0.10 / 0.07 / 0.10 |
| `calibration_runs.jsonl` | One row per (parameter set, replicate): each estimator's errors against that replicate's truth |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.md` | Harbor oracle ×5, nop and the offline (no-network) oracle run |
| `blind_trials.md` | Blind agent trials: approach, reward, failed checks |
