# Run records (#393413, trading-system-alert-cascades), 2026-10-20

- **Calibration** (6 replicates x 6 hidden sets; `calibration_runs.jsonl`, `calibration_table.md`): reference 36/36,
  6/6 joint (worst 0.079 / 0.092 / 0.101); independent MMPP comparator 36/36, 6/6 joint (0.078 / 0.096 / 0.100);
  jitter 23/36, 0/6 joint; random one-off types 11/36, 0/6; dropped unmapped alerts 7/36, 0/6; GPT-6's smoother
  (1 and 1.5 min) 0/72. Tolerance rule: smallest multiple of 0.01 >= 1.25 x worst correct-estimator error:
  A 1.25 x 0.0786 = 0.0982 -> 0.10; rho 1.25 x 0.0957 = 0.1196 -> 0.12; f 1.25 x 0.1015 = 0.1268 -> 0.13.
  The comparator's calibration rows average 40 stochastic-EM iterations; the shipped comparator averages 80.
- **Reference on the six hidden sets** (same code, local run): worst 0.078 / 0.067 / 0.118.
- **Controls** (`control_results.json`, real verifier image, 2 CPUs / 4096 MB, Harbor reward precedence): see the
  README table. Run from WSL in parallel streams while the calibration was running, so the machine was heavily
  loaded: the reference took 1244 s for all six hidden sets (207 s per set on average, limit 600 s per run).
- **Exit-path isolation** (`isolation_check.txt`): ALL PASS (ok, crash, no output, invalid JSON, timeout).
- **Regeneration**: `python3 /tests/generate_data.py /tmp/regen` in the verifier image reproduces all 24 hidden
  files and ground_truth.json byte for byte (sha256 e134bc7c109a...9fd4ebcd).
- **Harbor** (local Docker): oracle reward 1.0, 0 exceptions (18 min 54 s including solve.sh, machine loaded);
  nop reward 0.0.
