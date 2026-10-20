# Run records (#393540, batch-pipeline-sampled-error-cascades), 2026-10-20

- **Calibration** (3 replicates x 6 hidden sets, fresh seeds; `calibration_runs.jsonl`, `calibration_table.md`):
  reference 18/18, 3/3 joint (worst 0.091 / 0.062 / 0.081); independent MMPP comparator 18/18, 3/3 joint
  (0.098 / 0.085 / 0.107). Tolerance rule: smallest multiple of 0.01 >= 1.25 x worst correct-estimator error:
  A 1.25 x 0.0980 = 0.1225 -> 0.13; rho 1.25 x 0.0848 = 0.1060 -> 0.11; f 1.25 x 0.1074 = 0.1343 -> 0.14.
  Shortcut estimators: every one 0/3 joint (see `calibration_table.md`).
- **Reference on the six shipped hidden sets** (same code, local run): hidden_1 0.026 / +0.024 / 0.033,
  hidden_2 0.048 / +0.055 / 0.055, hidden_3 0.033 / -0.017 / 0.044, hidden_4 0.046 / +0.017 / 0.045,
  hidden_5 0.078 / -0.047 / 0.066, hidden_6 0.030 / +0.014 / 0.043 (max |A| error / signed rho error / max f error).
- **Imputation check** (development dataset 1, first run of the reference with a 40-iteration burn-in; the
  shipped code uses 60): at the end of the run the sampler holds 12,053 unlogged errors (4,280 / 4,896 / 2,877 by
  type) against the true 12,526 (10,985 sampled out + 1,541 in outages); estimate 0.036 / -0.003 / 0.027. The
  logged-only warm-up fit puts the diagonal at 0.19 / 0.14 / 0.18 against the true 0.34 / 0.28 / 0.30. The
  shipped code on the same dataset: 0.032 / +0.008 / 0.021 (max |A| error / signed rho error / max f error).
- **Determinism**: two runs of the reference on development dataset 1 give byte-identical output (the block sweep
  runs in parallel over nights, each night with its own fixed seed).
- **Controls** (`control_results.json`, real verifier image with the final tolerances, 2 CPUs / 4096 MB, Harbor
  reward precedence): all 26 as expected, no reward.json left (README table). Graded from WSL in two parallel streams on a fully loaded machine: the reference took 683 s for all six hidden sets (114 s per set on average, limit 600 s per run).
- **Exit-path isolation** (`isolation_check.txt`): ALL PASS (ok, crash, no output, invalid JSON, timeout).
- **Regeneration**: `python3 /tests/generate_data.py /tmp/regen` in the verifier image reproduces all 24 hidden
  files and ground_truth.json byte for byte (sha256 491b77b3f39d66004056a9a96d32fcda53b0fcdd27c5671a9ad6e00048af26b4).
- **Harbor** (local Docker): oracle reward 1.0, 0 exceptions (15 min 7 s including solve.sh on the three development datasets; final code and tolerances); nop reward 0.0. An earlier Harbor run with provisional tolerances (0.11 / 0.13 / 0.13, before calibration finished) also gave oracle 1.0 and nop 0.0.
