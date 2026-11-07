# Evidence records

The raw records behind the README's Verification section. Shipped for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt`, `calibration_runs.jsonl` | Per-dataset errors and pass rates at 0.50 / 0.10; one row per (parameter set, replicate) with each estimator's errors and fitted matrix |
| `premise_facts.txt`, `level_bounds.txt` | Numbers behind the Physical premise table and the data-generation section, the text plots of the synthetic data, and the level bounds on all nine datasets |
| `control_results.json` | Every control graded by the final verifier image: reward, failed checks, CTRF record counts, runtime, whether a `reward.json` was left |
| `alternatives_and_runs.txt` | The five verifier runs on the identical oracle artifact, the reference's errors and estimates against the truth, the two correct alternatives and their distance from the reference |
| `determinism/run_1` ... `run_5` | Raw `reward.txt`, `ctrf.json` and `diagnostics.json` of those five runs |
| `offline_oracle.txt`, `regeneration.txt` | Offline oracle run (agent image, no network, `solve.sh`); byte-for-byte regeneration of the data |
| `fault_probes.txt` | The reward file after a collection error, the time bound, `SIGTERM` and `SIGKILL`; the read-only deliverable probe |
| `isolation_check.txt` | `tests/isolation_check.py` on every exit path and run limit |
| `network_probe_estimator.py`, `network_block_check.txt` | The no-network filter checked in the verifier image run with internet reachable (earlier verifier) |
| `mmpp_comparator.py`, `controls.py` | The comparator and every control, including `hmm_coarse`, as graded |
| `identifiability.py`, `ident_kernelbounds.py`, `identifiability.json` | Second-order (Whittle) identifiability analysis |
| `runs.txt` | Earlier run records, on the earlier verifier |
| `scripts/` | The scripts that produced the controls, the comparison, the facts and the calibration |
