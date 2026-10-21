# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Tolerance rule with its numbers, and per-estimator / per-dataset errors and pass rates at 0.12 / 0.09 / 0.12 |
| `facts.txt` | Measured facts behind the instruction's bounds (shape ratio, level spread and correlation, kernel and logging probabilities, error counts, unlogged shares) |
| `calibration_runs.jsonl` | One row per (parameter set, replicate, estimator): errors against that replicate's truth and the estimates |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Isolation, network block, regeneration check, offline oracle run, Harbor oracle and nop |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout) |
| `mmpp_comparator.py` | The structurally independent comparator (finite-state Markov-modulated level + the same imputation of the unlogged errors), graded as the control `mmpp` |
