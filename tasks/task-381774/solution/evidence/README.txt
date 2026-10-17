# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration.txt`, `calibration_table.txt` | How the tolerance was calibrated: procedure, estimators, pass rates |
| `calibration_runs.jsonl` | One row per (hidden parameter set, replicate): every estimator's estimate and the truth |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Harbor oracle and nop runs, the offline oracle check and the generator reproduction check |
| `blind_trials.txt` | Blind agent trials: protocol, approach, errors on the hidden datasets |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): files in /tmp, /var/tmp and /dev/shm, a System V segment, a same-group child ignoring SIGTERM and a detached process are left by a probe; processes, files anywhere and IPC objects of the runner are audited after each run |
| `identifiability_bounds.py`, `identifiability.txt` | Every generated dataset satisfies the bounds the instruction discloses (smooth component size and correlation, noise level, jump rate) |
