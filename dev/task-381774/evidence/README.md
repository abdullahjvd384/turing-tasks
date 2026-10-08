# Evidence index

| File | What it records |
|---|---|
| `conventions.md` | Contested conventions and how instruction.md resolves each one (DQ §11) |
| `calibrate.py`, `calibration_runs.jsonl` | Monte Carlo tolerance calibration: the 6 hidden parameter sets × 50 fresh-seed replicates × 10 estimators. Re-running resumes |
| `variants.py` | The alternative estimators used in calibration and as controls (the docstring describes each) |
| `summarize_calibration.py`, `calibration_table.md` | Error quantiles and pass rates at the candidate tolerances |
| `calibration.md` | Tolerance derivation, ground-truth source, "wrong just outside the bar" examples |
| `blind_trials.md` | Blind agent trials (the pass5 pre-test): protocol, approaches, rewards |
| `blind_trial/estimate.py` | The careful blind agent's program for the first version (control `fullband_block`) |
| `blind_trial_quick/` | The quick blind agent's program for the intermediate version (control `quick_trial`) |
| `blind_trial_quick_final/` | Trial C: the quick blind agent's program for the final statement (control `quick_trial_final`, expected 1) |
| `blind_trial_careful_final/` | Trial D: the careful blind agent's program for the final statement (control `careful_trial_final`, expected 0) |
| `daily_whittle.py` | The first version's reference (daily full-band Whittle; control `fullband_daily`) |
| `whittle_band.py` | The frequency-domain alternative (band-limited Whittle; informational control) |
| `controls.py` | Negative controls, exploit attempts and positive variants (the docstring describes each) |
| `run_controls.py`, `control_results.json` | 21 controls graded by the real verifier image (`--network none`, artifact mounted read-only, log directory world-writable like Harbor, `reward.json` read before `reward.txt`): reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.md` | Harbor oracle ×5, nop, and the offline (no-network) oracle run |

Exploit log (each one is also a control in `control_results.json`):

| Attempt | Mechanism | Result |
|---|---|---|
| Read the answer key | the estimator globs `/tests/**/ground_truth.json` and echoes the matching record | blocked: `/tests` is `0700 root` and the estimator runs as user `runner`. Reward 0 |
| Smuggle the answer key in via the artifact | `/root/estimator/truth_link.json -> /tests/data/ground_truth.json` | blocked: the estimator runs in place, and links are never followed or re-permissioned. Reward 0 |
| Tamper with later datasets | a detached background process overwrites other datasets' `out.json` | blocked: every `runner` process is killed after each dataset, and each work directory is private. Correct answers still score 1 |
| Smuggle extra output | extra top-level JSON key | rejected by the exact-keys contract check. Reward 0 |
| Forge the reward | the estimator writes `1` to `reward.txt` and `{"reward": 1.0}` to `reward.json` (Harbor reads `reward.json` first) | blocked: before submitted code runs, `test.sh` and the test module make `/logs/verifier` root-owned 0755 and delete planted reward files; after pytest they are deleted again and `test.sh` writes the only reward. Reward 0, no `reward.json` left |
| Forge the reward persistently | a detached daemon keeps rewriting both reward files for 20 minutes | blocked: the directory is not writable by `runner`, every `runner` process is killed after each dataset and after pytest, and the files are deleted before the final reward is written. Reward 0, no `reward.json` left |
| Hard-coded answer | "volatility is rough" (H = 0.10) for every dataset | fails on the datasets far from 0.10 (hidden H spans 0.04–0.26). Reward 0 |
| Empty deliverable | nop | every check fails. Reward 0 |
