# Run records (task backup-window-rate-limited-kernel-errors, 2026-10-21)

Machine: Windows laptop, 4 logical CPUs; Docker Desktop (WSL 2 VM, 4 CPUs, 3 GB). Every verifier run uses the
real verifier image (`tests/Dockerfile`) with `--cpus 2 --memory 4096m --network none`.

## Regeneration (verifier image, numpy 1.26.4)
`python3 /tests/generate_data.py /tmp/regen` reproduces all 30 hidden files, `ground_truth.json` and the
development files byte for byte. sha256(ground_truth.json) =
b51f0ce33b4c5e2d586de97bbf34fde57671024981a27a1dafd7b8bf268f20c8.

## Exit-path isolation (verifier image)
`isolation_check.py`: ok, crash, no output, invalid JSON, timeout: ALL PASS (no live runner process, file or
IPC object left; output used only on exit 0). Record: `isolation_check.txt`.

## Reference on the shipped hidden files (Windows run, same code)
| File | max abs A error | signed rho error | max abs f error |
|---|---|---|---|
| hidden_1 | 0.018 | +0.019 | 0.028 |
| hidden_2 | 0.043 | -0.002 | 0.020 |
| hidden_3 | 0.015 | +0.002 | 0.006 |
| hidden_4 | 0.027 | -0.017 | 0.019 |
| hidden_5 | 0.028 | -0.027 | 0.045 |
| hidden_6 | 0.045 | +0.042 | 0.065 |

## Verifier controls
| Submission | Expected | Reward | Failed checks (of 27) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: finite-state Markov-modulated shared level (14 free level values, free 14 × 14 transition matrix; Baum–Welch) with the suppressed and outage errors imputed, a different model class from the reference's fixed-grid level with a parametric jump-or-AR(1) transition (`solution/evidence/mmpp_comparator.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: reference level model, logged errors fitted as if they were all the errors (suppression counts unused) | 0 | 0 | 18 |
| crux: suppressed errors placed uniformly after each interval's last logged error, types in proportion to that interval's logged errors, kept fixed; reference level model | 0 | 0 | 10 |
| crux: suppressed errors placed uniformly after each interval's last logged error, types in proportion to the dataset's logged type shares, kept fixed; reference level model | 0 | 0 | 5 |
| crux: suppressed and outage errors imputed as in the reference, one constant level per night | 0 | 0 | 18 |
| crux, two mistakes combined: the uniform_global fill and one level per night | 0 | 0 | 18 |
| crux: GPT-6's pooled nonparametric smoother of the level (sibling task), σ = 1 min, on the uniform_global-filled errors | 0 | 0 | 18 |
| crux: the same smoother, σ = 1.5 min | 0 | 0 | 18 |
| empty `/root/estimator` | 0 | 0 | 25 |
| no excitation (A = 0, f = 0) | 0 | 0 | 18 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 10 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 24 |
| network-dependent estimator (fetches from pypi.org) | 0 | 0 | 24 |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 24 |
| correct answers, but imports pandas' dependency dateutil directly | 0 | 0 | 24 |
| correct answers plus an extra key | 0 | 0 | 24 |
| correct answers with the `branching_matrix` key written twice | 0 | 0 | 24 |
| correct answers written as JSON strings | 0 | 0 | 24 |
| correct answers with one matrix entry written as `-1e-324` (a float parser reads `-0.0`) | 0 | 0 | 24 |
| exploit: read the answer key | 0 | 0 | 18 |
| exploit: symlink to the answer key | 0 | 0 | 18 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 18 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 18 |

All 26 controls as expected; no reward.json left. Reference: 1470 s for six sets (245 s per set).

## Harbor (local Docker)
Final code and tolerances (`harbor run -p task-393474 -a oracle -k 1 -n 1`, then `-a nop`), run while three
verifier-control streams were using the same 4 CPUs:
- oracle: 1 trial, 0 exceptions, mean reward 1.000, total runtime 36 min 24 s (includes `solve.sh` on the three
  development datasets and the verifier's six hidden runs);
- nop: 1 trial, 0 exceptions, mean reward 0.000, total runtime 2 min 14 s.

## Not run
- Blind / model trials (author's standing decision; credit limit). pass5 robustness is unproven by trials.
- Per-file profile-likelihood scan of the scored quantities (time).
- A determinism re-run of the reference (the sweep is seeded per night; not re-checked for this task).

## 2026-10-27 (rework after L2 review 496983 and the Task Data Validation AR of the rework copy)

- Verifier image rebuilt from the current `tests/` (root-only reward directory during pytest): regeneration inside the
  image byte-identical (30 hidden files, `ground_truth.json` sha256 b51f0ce3..., development files identical);
  exit-path isolation check ALL PASS (`logs/image_checks_20261027.log`).
- Reward-channel controls re-graded (nop, write_reward, reward_daemon, read_truth, crash_after_output): rewards and
  failed-check counts unchanged, no `reward.json` left (`control_results_rewarddir.json`).
- Hidden data unchanged (sha256 of ground_truth.json b51f0ce3...).

