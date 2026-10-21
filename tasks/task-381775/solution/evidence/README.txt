# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Per-estimator error summaries and pass rates at the stated tolerances, and the tolerance rule |
| `calibration_runs.jsonl` | One row per (hidden parameter set, replicate): the reference's estimate, runtime and that replicate's truth (120 rows) |
| `calibration_runs_variants.jsonl` | The positive variants and the free-G variant, 6 replicates per hidden set |
| `logpoly_comparator.py` | The structurally independent correct method (log-polynomial G, normal-CDF transitions of p, numerical Z(s)), written separately from the reference |
| `calibration_logpoly.jsonl` | Its calibration: 3 replicates per hidden set, same seeds as the reference's first 3 (18 rows) |
| `calibration_traps.jsonl` | The same for the trap controls (the mistakes the task is built to catch) |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Harbor oracle x5, nop, the offline (no-network) oracle run and the generator reproduction check |
| `blind_trials.txt` | Blind agent trials: protocol, approach, reward and errors on the hidden literatures |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): a probe leaves files in /tmp, /var/tmp and /dev/shm, a System V segment, a same-group child ignoring SIGTERM and a detached process; processes, files anywhere and IPC objects of the runner are audited after each run |
| `g_bounds.txt` | The stated restriction on $ G $ (standard deviation, mass outside $ [-3, 3] $), checked exactly for every literature |
