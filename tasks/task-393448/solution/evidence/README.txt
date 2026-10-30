# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Tolerance rule with its numbers, and per-estimator / per-dataset errors and pass rates at 0.11 / 0.13 / 0.13 |
| `facts.txt` | Measured facts behind the instruction's bounds (shape ratio, level spread and correlation, kernel and lockout values, alarm counts, suppressed shares) |
| `calibration_runs.jsonl` | One row per (parameter set, replicate, estimator): errors against that replicate's truth and the estimates |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Run records: calibration, reference on the hidden sets, sampler check, determinism, isolation, regeneration, Harbor oracle and nop |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout) |
| `final_validation.txt` | Final-version validation (2026-10-30): offline oracle run, five verifier runs on the identical oracle artifact (rewards, CTRF outcomes and `diagnostics.json` compared), the two correct alternatives with their per-set errors and differences from the reference, reward fault probes |
| `outage_facts.txt` | Generator parent labels: outage time share, alarms in outages, recorded alarms with an outage or suppressed parent, largest fraction shift if outage children were read as background |
| `determinism/run_{1..5}/` | The five verifier runs on the identical oracle artifact: `diagnostics.json` (every submitted value and its errors, per hidden set), `ctrf.json`, the pytest `-rA` output and the reward |
| `scripts/` | The scripts that produced the controls (`controls.py`, `run_controls.py`, `smoother_core.py`), the facts (`facts.py`, `outage_facts.py`) and `final_validation.txt` (`summarize_final.py`); paths are relative to the authoring tree |
| `full_imputation_variant.py` | Second correct alternative: the reference with the outage alarms imputed as well, graded as the control `full_imputation` |
| `mmpp_comparator.py` | The structurally independent comparator (finite-state Markov-modulated level + the same imputation of the alarms suppressed by the lockouts), graded as the control `mmpp` |
