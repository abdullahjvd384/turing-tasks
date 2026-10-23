# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `agent_programs_v110.txt` | Saved blind-trial programs re-graded on version 1.1.0 by the real verifier |
| `calibration_table.txt` | Per-estimator error summaries and pass rates at the stated tolerances, and the tolerance rule |
| `calibration_runs.jsonl` | One row per (hidden parameter set, replicate): the reference's and the positive variants' estimates and that replicate's truth |
| `calibration_traps.jsonl` | The same for the trap controls (the mistakes the task is built to catch) |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Harbor oracle x5, nop, the offline (no-network) oracle run and the generator reproduction check |
| `blind_trials.txt` | Blind agent trials: protocol, approach, reward and errors on the hidden line lists |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): the probe leaves files in /tmp, /var/tmp and /dev/shm, a System V segment, a same-group child ignoring SIGTERM and a detached process; processes, files anywhere and IPC objects of the runner are audited after each run |
| `identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`, `edge_check.py`, `identifiability_edge.txt`, `identifiability_unimodal_slope_only.txt` | The disclosed restrictions hold on every generated line list; exact mixed-integer worst case of the quantile gap between two incubation densities with identical daily-onset probabilities (none, unimodal + slope only, all three restrictions; medians below 2 days in the edge check) |
