# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration.txt` | How the tolerances were checked: procedure, estimators, pooled results |
| `calibration_table.txt` | Per-dataset error quantiles and pass rates at the tolerances 0.10 / 0.07 / 0.10 |
| `calibration_runs.jsonl` | One row per (parameter set, replicate): each estimator's errors against that replicate's truth |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Harbor oracle and nop runs and the offline (no-network) oracle run |
| `blind_trials.txt` | Blind agent trials: approach, reward, failed checks |
| `identifiability.py`, `identifiability.json`, `identifiability_restricted_tau420_var2.json`, `identifiability_restricted_tau420_var2_kernelbounds.json` | Second-order (Whittle) identifiability analysis of the stated model: for every hidden set and scored quantity, the closest alternative shifted by its tolerance, with the level unrestricted, with the correlation bound, and with the bound plus the kernel ranges (the statement) |
| `network_probe_estimator.py`, `network_block_check.txt` | The no-network filter checked in the verifier image run WITH internet access: the probe estimator's IPv4/IPv6 sockets are refused and its HTTPS request fails, AF_UNIX and numba parallel still work |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): the probe leaves files in /tmp, /var/tmp and /dev/shm, a System V segment, a same-group child ignoring SIGTERM and a detached process; processes, files anywhere and IPC objects of the runner are audited after each run |
