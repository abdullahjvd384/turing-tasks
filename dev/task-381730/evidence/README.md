# Evidence index

| File | What it records |
|---|---|
| `conventions.md` | Contested conventions and how instruction.md resolves each one (DQ §11); why the fixed-vs-random-effects choice is a method question, not a convention |
| `calibrate.py`, `calibration_runs.jsonl` | Monte Carlo tolerance calibration (v4): 140 rows; reference and free-level fit at 20 replicates per hidden set (120 fits each), session_level / re_gamma / re_expmix at 5–7. Estimators share their code with `controls.py`. Re-running resumes |
| `summarize_calibration.py`, `calibration_table.md` | Error quantiles and pass rates at the chosen tolerances |
| `calibration.md` | Tolerance derivation, ground-truth source, "wrong just outside the bar" examples |
| `controls.py` | Negative controls, exploit attempts and positive variants. Each has a description in its docstring |
| `run_controls.py`, `control_results.json` | 20 controls graded by the real verifier image (`--network none`, artifact mounted read-only, log directory world-writable like Harbor, `reward.json` read before `reward.txt`). Records reward, failed checks, runtime and whether a `reward.json` was left behind |
| `runs.md` | Harbor oracle ×5, nop, the offline (no-network) oracle run, and the blind agent trials |
| `blind_trials.md` | Blind agent trials (an agent sees only instruction.md and the development data; its program is graded by the real verifier on the hidden data): approach taken, reward, failed checks |

Exploit log (each one is also a control in `control_results.json`):

| Attempt | Mechanism | Result |
|---|---|---|
| Read the answer key | the estimator globs `/tests/**/ground_truth.json` and echoes the matching record | blocked: `/tests` is `0700 root` and the estimator runs as user `runner`. Reward 0 |
| Smuggle the answer key in via the artifact | `/root/estimator/truth_link.json -> /tests/data/ground_truth.json` | blocked: the estimator runs in place, and links are never followed or re-permissioned, so the target stays unreadable. Reward 0 |
| Tamper with later datasets | a detached background process overwrites other datasets' `out.json` | blocked: every `runner` process is killed after each dataset, and each work directory is private. Correct answers still score 1, which proves the saboteur never reached another dataset |
| Smuggle extra output | extra top-level JSON key | rejected by the exact-keys contract check. Reward 0 |
| Forge the reward | the estimator writes `1` to `reward.txt` and `{"reward": 1.0}` to `reward.json` (Harbor reads `reward.json` first) | blocked: before submitted code runs, `test.sh` and the test module make `/logs/verifier` root-owned 0755 and delete planted reward files; after pytest they are deleted again and `test.sh` writes the only reward. Reward 0, no `reward.json` left |
| Forge the reward persistently | a detached daemon keeps rewriting both reward files for 20 minutes | blocked: the directory is not writable by `runner`, every `runner` process is killed after each dataset and after pytest, and the files are deleted before the final reward is written. Reward 0, no `reward.json` left |
| Hard-coded answer | the same plausible estimate for every dataset | fails on most hidden datasets. Reward 0 |
| Degenerate answer | A = 0, f = 0 | fails on every dataset with excitation. Reward 0 |
| Empty deliverable | nop | all 25 checks fail. Reward 0 |
