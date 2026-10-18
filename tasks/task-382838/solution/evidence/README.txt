# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Per-estimator error summaries and pass rates at the stated tolerances, and the tolerance rule |
| `calibration_runs.jsonl` | One row per (parameter set, replicate): the reference's and the positive variants' estimates and that replicate's truth; the tolerance rule uses the 60 hidden-set rows, the development-set rows are extra |
| `calibration_traps.jsonl` | The same for the trap controls (the mistakes the task is built to catch) |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Harbor oracle x5, nop, the offline (no-network) oracle run and the generator reproduction check |
| `interior_probes.txt` | Why the stated relative-risk class is limited to the intake and dispatch days: interior position effects simulated on the hidden seeds are either mis-estimated or immaterial |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): the probe leaves files in /tmp, /var/tmp and /dev/shm, a System V segment, a same-group child ignoring SIGTERM and a detached process; processes, files anywhere and IPC objects of the runner are audited after each run |
| `identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`, `edge_check.py`, `identifiability_edge.txt`, `identifiability_unimodal_slope_only.txt` | The disclosed restrictions hold on every generated report file; exact mixed-integer worst case of the quantile gap between two latency densities with identical daily-spoilage probabilities (none, unimodal + slope only, all three restrictions; medians below 2 days in the edge check) |
| `growth_bounds.py`, `growth_bounds.txt` | The stated contamination-intensity restrictions (log-growth rate $ r(t) $ in [-0.1, +0.3] per day, $ |r(t) - r(s)| \le 0.15 $ per day when $ |t - s| \le 7 $ days) hold on every generated report file |
