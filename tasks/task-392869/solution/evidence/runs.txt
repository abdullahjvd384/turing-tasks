# Earlier run records (#392869, then named live-stream-engagement-cascades), 2026-10-19

These records are from the first version. The data, ground truth and tolerances are those of the current version; the verifier has
been changed since, so the final-version results are in `alternatives_and_runs.txt` and `control_results.json`, not here. The first
version told the same data with other labels for the three event types and the shared level, and named the files `engagement.csv` and
`broadcasts.csv`; the current version tells them as the trades of one stock on three venues (`events.csv`, `sessions.csv`). Every
number is unchanged.

- **Calibration** (3 replicates x 6 hidden sets, 5 estimators; `calibration_runs.jsonl`, `calibration_table.txt`):
  reference 18/18, 3/3 joint (worst 0.070 / 0.079 / 0.098); independent MMPP comparator 18/18, 3/3 joint
  (0.085 / 0.079 / 0.096); jitter 9/18, 0/3 joint; GPT-6's smoother (1 and 1.5 min) 0/36.
  Tolerance rule: smallest multiple of 0.01 >= 1.25 x worst correct-estimator error:
  A 1.25 x 0.0853 = 0.1066 -> 0.11; rho 1.25 x 0.0789 = 0.0986 -> 0.10; f 1.25 x 0.0984 = 0.1231 -> 0.13.
- **Reference on the six hidden sets** (same code, local run): worst 0.073 / 0.046 / 0.094.
- **Controls** (`control_results.json`, real verifier image, 2 CPUs / 4096 MB, Harbor reward precedence):
  all 25 as expected; reference and comparator reward 1 (0 of 27 failed; 278 s and 303 s for six sets);
  jitter 0 (4 failed), recorded times 0 (13), mid-minute 0 (12), smoother 1 / 1.5 / 2 / 6 min 0 (16 / 17 / 18 / 18);
  every exploit 0; both isolation probes 1; no reward.json left. The first reference/comparator runs were
  killed by a Docker restart on the shared machine (exit 137, no verdict) and re-graded alone.
- **Exit-path isolation** (`isolation_check.txt`): ALL PASS.
- **Regeneration**: `python3 /tests/generate_data.py /tmp/regen` in the verifier image reproduces all 18
  hidden files and ground_truth.json byte for byte (sha256 39868599a13b...f807d4fea).
- **Offline oracle check**: agent image builds, no tests/solution/hidden data inside, /root/estimator empty,
  solve.sh exit 0 with --network none (3 development sets).
