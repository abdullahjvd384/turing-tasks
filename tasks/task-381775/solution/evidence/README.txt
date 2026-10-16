# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Per-estimator error summaries and pass rates at the stated tolerances, and the tolerance rule |
| `calibration_runs.jsonl` | One row per (hidden parameter set, replicate): the reference's estimate, runtime and that replicate's truth (120 rows) |
| `calibration_runs_variants.jsonl` | The positive variants and the free-G variant, 6 replicates per hidden set |
| `calibration_traps.jsonl` | The same for the trap controls (the mistakes the task is built to catch) |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Harbor oracle x5, nop, the offline (no-network) oracle run and the generator reproduction check |
| `blind_trials.txt` | Blind agent trials: protocol, approach, reward and errors on the hidden literatures |
| `g_bounds.txt` | The stated restriction on $ G $ (standard deviation, mass outside $ [-3, 3] $), checked exactly for every literature |
