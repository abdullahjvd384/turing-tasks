# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Tolerance rule with its numbers, and per-estimator / per-dataset errors and pass rates at 0.12 / 0.09 / 0.12 |
| `calibration_runs.jsonl` | One row per (parameter set, replicate, estimator): errors against that replicate's truth and the estimates |
| `facts.txt`, `premise_facts.txt` | Measured facts behind the instruction's bounds and the README's Physical premise table and approximations |
| `control_results.json` | Every control graded by the final verifier image: reward, failed checks, CTRF record counts, runtime, whether a `reward.json` was left |
| `alternatives_and_runs.txt` | The five verifier runs on the identical oracle artifact, the reference's errors, the two correct alternatives and their distance from the reference |
| `determinism/run_1` ... `run_5` | Raw `reward.txt`, `ctrf.json` and `diagnostics.json` of those five runs |
| `offline_oracle.txt` | Offline oracle run: agent image, no network, `solve.sh`, exit status, artifact hash |
| `fault_probes.txt` | The reward file after a collection error, the time bound, `SIGTERM` and `SIGKILL` |
| `host_load_timeouts.txt` | Earlier batch of verifier runs on an oversubscribed host, in which runs exceeded the 600-s limit |
| `isolation_check.txt` | `tests/isolation_check.py` on every exit path (ok, crash, no output, invalid JSON, timeout) |
| `runs.txt` | Earlier run records, on the earlier verifier |
| `mmpp_comparator.py`, `finer_grid_variant.py` | The two correct alternatives, graded as the controls `mmpp` and `finer_grid` |
| `scripts/` | The scripts that produced the controls, the comparison and the facts |
| `synthetic_plots.py`, `synthetic_plots.txt` | Text plots of the synthetic development data behind the README |
