# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Per-estimator error summaries and pass rates at the stated tolerances, and the tolerance rule |
| `calibration_runs.jsonl` | One row per (hidden parameter set, replicate): the reference's estimate, the structurally independent method's estimate where it was run, and that replicate's truth; the tolerance rule uses all of them |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Harbor oracle, nop and the generator reproduction check |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): the probe leaves files in /tmp, /var/tmp and /dev/shm, a System V segment, a same-group child ignoring SIGTERM and a detached process; processes, files anywhere and IPC objects of the runner are audited after each run |
| `identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`, `edge_check.py`, `identifiability_edge.txt` | The disclosed restrictions hold on every generated report file; exact mixed-integer worst case of the quantile gap between two latency densities with identical daily-onset probabilities under the washdown-window kernel of each hidden file (all three restrictions; medians below 2 days in the edge check) |
| `profile_quantiles.py`, `profile_quantiles.txt` | Finite-sample identifiability on the graded files: for every hidden file and both scored quantiles, the reference refitted with the quantile pinned at truth - tolerance and truth + tolerance (everything else free) and the log-likelihood difference to the best fit (all at least 3.0) |
| `controls_real_errors.txt` | The accuracy controls' and the roster models' stand-in estimators' errors on the six real hidden report files, without the time limit |
| `probe_v5.txt` | Design probe of the previous version (v5; cited in `runs.txt`) |
| `growth_bounds.py`, `growth_bounds.txt` | The stated exposure-intensity restrictions (log-growth rate in [-0.1, +0.3] per day, change at most 0.15 per day within seven days) hold on every generated report file |
