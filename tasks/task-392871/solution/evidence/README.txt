# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Per-estimator error summaries and pass rates at the stated tolerances, and the tolerance rule |
| `calibration_runs.jsonl` | One row per (parameter set, replicate): the reference's and the positive variants' estimates and that replicate's truth; the tolerance rule uses the 51 hidden-set rows, the development-set rows are extra |
| `calibration_traps.jsonl` | The same for the trap controls (the mistakes the task is built to catch) |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Harbor oracle x5, nop, the offline (no-network) oracle run and the generator reproduction check |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): the probe leaves files in /tmp, /var/tmp and /dev/shm, a System V segment, a same-group child ignoring SIGTERM and a detached process; processes, files anywhere and IPC objects of the runner are audited after each run |
| `identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`, `edge_check.py`, `identifiability_edge.txt`, `identifiability_unimodal_slope_only.txt` | The disclosed restrictions hold on every generated claim file; exact mixed-integer worst case of the quantile gap between two latency densities with identical daily-failure probabilities (none, unimodal + slope only, all three restrictions; medians below 2 days in the edge check) |
| `profile_day_effects.py`, `profile_mle.py`, `profile_ridge_h6.py`, `profile_summary.py`, `profile_hidden_*.jsonl`, `profile_ridge_hidden_6.jsonl`, `profile_summary.txt` | Finite-sample identifiability on the six graded files: the reference refitted with the check-in and check-out factors fixed on a grid (plus the free maximum-likelihood pair and the hidden_6 ridge), the profile objective and the quantile errors of every pair |
| `controls_real_errors.txt` | The accuracy controls' errors on the six real hidden claim files (control code run without the time limit) |
| `growth_bounds.py`, `growth_bounds.txt` | The stated exposure-intensity restrictions (log-growth rate in [-0.1, +0.3] per day, change at most 0.15 per day within seven days) hold on every generated claim file |
