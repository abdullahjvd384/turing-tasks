# Run records (#393406, sorting-hub-fault-cascades), 2026-10-19/20

- **Calibration** (3 replicates x 6 hidden sets, 6 estimators; `calibration_runs.jsonl`, `calibration_table.txt`):
  reference 18/18, 3/3 joint (worst 0.078 / 0.102 / 0.096); independent MMPP comparator 18/18, 3/3 joint
  (0.079 / 0.121 / 0.119); jitter 6/18, 0/3 joint; redraw (interval-averaged) 5/18, 0/3 joint; GPT-6's
  smoother (1 and 1.5 min) 0/36.
  Tolerance rule: smallest multiple of 0.01 >= 1.25 x worst correct-estimator error:
  A 1.25 x 0.0794 = 0.0993 -> 0.10; rho 1.25 x 0.1207 = 0.1509 -> 0.16; f 1.25 x 0.1191 = 0.1489 -> 0.15.
- **Reference on the six hidden sets** (same code, local run): worst 0.071 / 0.055 / 0.099.
- **Controls** (`control_results.json`, real verifier image, 2 CPUs / 4096 MB, Harbor reward precedence):
  all 26 as expected; reference and comparator reward 1 (0 of 27 failed; 364 s and 378 s for six sets,
  two streams in parallel); jitter 0 (6 failed), redraw 0 (5), poll time 0 (13), mid-interval 0 (13),
  smoother 1 / 1.5 / 2 / 6 min 0 (14 / 14 / 14 / 17); every exploit 0; both isolation probes 1; no
  reward.json left. `symlink_truth` graded from WSL (Windows cannot create the link).
- **Exit-path isolation** (`isolation_check.txt`): ALL PASS.
- **Regeneration**: `python3 /tests/generate_data.py /tmp/regen` in the verifier image reproduces all 24
  hidden files and ground_truth.json byte for byte (sha256 0be2053cf0c0...a68d264c).
- **Offline probe with internet**: test_graded_offline and test_package_allowlist pass in a verifier
  container that reaches pypi.org (HTTP 200).
- **Offline oracle check**: agent image builds, no tests/solution/hidden data inside, /root/estimator empty,
  solve.sh exit 0 with --network none (3 development sets, 116 s).
- **Harbor** (local): oracle 1.0, 0 exceptions, 7 min 12 s; nop 0.0.
