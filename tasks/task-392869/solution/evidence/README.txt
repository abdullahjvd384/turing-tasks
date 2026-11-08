# Evidence records

The raw records behind the README's Verification section. Shipped for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt`, `calibration_runs.jsonl` | Tolerance rule and per-estimator / per-dataset errors; one row per (parameter set, replicate, estimator) |
| `premise_facts.txt` | Numbers behind the Physical premise table and the data-generation section, and the text plots of the synthetic data |
| `control_results.json` | Every control graded by the final verifier image: reward, failed checks, CTRF record counts, runtime, whether a `reward.json` was left |
| `alternatives_and_runs.txt` | The five verifier runs on the identical oracle artifact, the reference's errors, the two correct alternatives and their distance from the reference |
| `determinism/run_1` ... `run_5` | Raw `reward.txt`, `ctrf.json` and `diagnostics.json` of those five runs |
| `offline_oracle.txt`, `regeneration.txt` | Offline oracle run (agent image, no network, `solve.sh`); byte-for-byte regeneration |
| `fault_probes.txt` | The reward file after a collection error, the time bound, `SIGTERM` and `SIGKILL`; the read-only deliverable probe |
| `isolation_check.txt` | `tests/isolation_check.py` on every exit path and run limit |
| `mmpp_comparator.py`, `finer_grid_variant.py`, `controls.py` | The two correct alternatives and every control, as graded |
| `runs.txt` | Earlier run records, on the earlier verifier |
| `scripts/` | The scripts that produced the controls, the comparison, the facts and the calibration |
