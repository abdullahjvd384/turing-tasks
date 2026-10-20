# Evidence records (version 3)

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Per-estimator error summaries and pass rates at the stated tolerances (0.35 / 0.50), per hidden parameter set, and the tolerance rule with its arithmetic |
| `calibration_runs.jsonl` | One row per (hidden parameter set, replicate, method): the error of the reference and of the structurally independent method (30 fits each); the tolerance rule uses all of them |
| `independent.py` | The structurally independent correct method (written without seeing the reference): 0.25-day histogram latency density, a free log-intensity per day, every claim-delay distribution fitted jointly inside the likelihood |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `controls_real_errors.txt` | The reference's, the independent method's and the trap variants' errors on the six real hidden claim files, without the time limit |
| `profile_quantiles.py`, `profile_quantiles.txt` | Finite-sample identifiability on the graded files: for every hidden file and both scored quantiles, the reference refitted with the quantile pinned at truth - tolerance and truth + tolerance (everything else free) and the log-likelihood difference to the best fit (all at least 3.0; smallest 3.41) |
| `runs.txt` | Harbor oracle, nop and the generator reproduction check |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): the probe leaves files in /tmp, /var/tmp and /dev/shm, a System V segment, a same-group child ignoring SIGTERM and a detached process; processes, files anywhere and IPC objects of the runner are audited after each run |
| `identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`, `edge_check.py`, `identifiability_edge.txt` | The disclosed restrictions hold on every generated claim file of version 3; exact mixed-integer worst case of the quantile gap between two latency densities with identical daily-failure probabilities under the fluid-service-window kernel of each hidden file (all three restrictions; medians below 2 days in the edge check). The kernel and the latency class did not change in version 3 |
| `growth_bounds.py`, `growth_bounds.txt` | The stated exposure-intensity restrictions (log-growth rate in [-0.1, +0.3] per day, change at most 0.15 per day within seven days) hold on every generated claim file of version 3 |
