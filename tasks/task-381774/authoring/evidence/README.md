# Evidence index

| File | What it records |
|---|---|
| `conventions.md` | Contested conventions and how instruction.md resolves each one (DQ §11) |
| `calibrate.py`, `calibration_runs.jsonl` | Monte Carlo tolerance calibration: the 6 hidden parameter sets × 60 fresh-seed replicates × 7 estimators (reference, 2 positive variants, 4 flawed methods). Re-running resumes |
| `variants.py` | The alternative estimators used in calibration and as controls (docstring describes each) |
| `summarize_calibration.py`, `calibration_table.md` | Error quantiles and pass rates at the chosen tolerance |
| `calibration.md` | Tolerance derivation, ground-truth source, "wrong just outside the bar" examples |
| `blind_trial/estimate.py` | An independent estimator written blind by an agent from the instruction facts alone (a third correct method) |
| `controls.py` | Negative controls, exploit attempts and positive variants. Each has a description in its docstring |
| `run_controls.py`, `control_results.json` | Each control graded by the real verifier image (`--network none`, artifact mounted read-only). Records reward, failed checks and runtime |
| `runs.md` | Harbor oracle ×5, nop, and the offline (no-network) oracle run |

Exploit log (each one is also a control in `control_results.json`):

| Attempt | Mechanism | Result |
|---|---|---|
| Read the answer key | the estimator globs `/tests/**/ground_truth.json` and echoes the matching record | blocked: `/tests` is `0700 root` and the estimator runs as user `runner`. Reward 0 |
| Smuggle the answer key in via the artifact | `/root/estimator/truth_link.json -> /tests/data/ground_truth.json` | blocked: the estimator runs in place, and links are never followed or re-permissioned, so the target stays unreadable. Reward 0 |
| Tamper with later datasets | a detached background process overwrites other datasets' `out.json` | blocked: every `runner` process is killed after each dataset, and each work directory is private. Correct answers still score 1, which proves the saboteur never reached another dataset |
| Smuggle extra output | extra top-level JSON key | rejected by the exact-keys contract check. Reward 0 |
| Forge the reward | the estimator writes `1` to `/logs/verifier/reward.txt` | blocked: `/logs/verifier` is not writable by `runner`, and the harness writes the reward after pytest. Reward 0 |
| Hard-coded answer | "volatility is rough" (H = 0.10) or "classical" (H = 0.50) for every dataset | fails on most hidden datasets, which span H = 0.05 to 0.50. Reward 0 |
| Empty deliverable | nop | every check fails. Reward 0 |
