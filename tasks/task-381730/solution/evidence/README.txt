# Evidence records (v1.1.0, 2026-11-14)

These files are the raw records behind the README's Verification section. They are shipped with the solution for
reviewers; agents never see `solution/`. Everything was run on the final code, verifier and images.

| File | What it records |
|---|---|
| `calibration.txt` | The tolerance rule (1.25 x the worst correct error over 60 fresh-seed fits, rounded up to 0.005), the procedure and the pooled results |
| `calibration_table.txt` | Per-specification error quantiles and pass rates at the tolerances 0.120 / 0.055 / 0.095 |
| `calibration_runs.jsonl` | One row per (parameter set, replicate): each estimator's errors against that replicate's truth |
| `final_validation.txt` | Summary (`compare_runs.py`): the offline oracle run, the five verifier runs on the identical oracle artifact, the two correct alternatives run live, every control, the reference against the truth |
| `offline_oracle.py`, `offline_oracle.txt` | The offline oracle run: agent image, `--network none`, `solve.sh`; the collected artifact |
| `verifier_runs.py`, `determinism/run_1` .. `run_5` | Five verifier runs on that artifact: reward, CTRF records, `diagnostics.json` |
| `alternatives.py`, `alternatives_results.json` | The two correct alternatives (coarse-grid HMM; Gaussian AR(1) log-level), graded live by the real verifier |
| `controls.py`, `run_controls.py`, `control_results.json`, `logs/<control>/` | Every control graded by the real verifier image (Harbor's `reward.json` precedence) with its CTRF and diagnostics |
| `collect_answers.py`, `oracle_answers.json`, `replay_answers.json`, `fixed_answer.json` | Stored estimates for the replayed negative science controls and the answer-echoing probes |
| `smoother_gpt.py` | GPT-6's pooled level smoother (from a sibling task), input adapted; negative control at two widths |
| `probes.py`, `probe_readonly.py`, `isolation_check.py`, `fault_probes.txt` | Reward fault probes (collection error, session bound, SIGTERM, SIGKILL), the read-only deliverable, regeneration of the hidden data inside the verifier image, and the exit-path / resource-limit isolation check |
| `synthetic_plots.py`, `synthetic_plots.txt` | Text plots of the synthetic data and the reference's estimates against the truth |
| `identifiability.py`, `identifiability.json`, `identifiability_restricted_tau420_var2.json`, `identifiability_restricted_tau420_var2_kernelbounds.json` | Second-order (Whittle) identifiability analysis at the v1.1.0 tolerances: for every hidden set and scored quantity, the closest alternative shifted by its tolerance, with the level unrestricted, with the correlation bound, and with the bound plus the kernel ranges (the statement) |
