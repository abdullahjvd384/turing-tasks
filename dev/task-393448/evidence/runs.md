# Run records (#393448, batch-plant-alarm-lockout-cascades), 2026-10-20

- **Calibration** (3 replicates x 6 hidden sets, fresh seeds; `calibration_runs.jsonl`, `calibration_table.md`):
  reference 18/18, 3/3 joint (worst 0.076 / 0.097 / 0.101); independent MMPP comparator 18/18, 3/3 joint
  (0.084 / 0.058 / 0.077). Tolerance rule: smallest multiple of 0.01 >= 1.25 x worst correct-estimator error:
  A 1.25 x 0.0838 = 0.1047 -> 0.11; rho 1.25 x 0.0973 = 0.1217 -> 0.13; f 1.25 x 0.1014 = 0.1268 -> 0.13.
  Shortcut estimators: see `calibration_table.md`.
- **Reference on the six shipped hidden sets** (same code, local run): hidden_1 0.052 / 0.019 / 0.049,
  hidden_2 0.074 / 0.077 / 0.035, hidden_3 0.036 / 0.014 / 0.026, hidden_4 0.048 / 0.037 / 0.072,
  hidden_5 0.039 / 0.008 / 0.044, hidden_6 0.051 / 0.034 / 0.066 (max |A| error / signed rho error / max f error).
- **Sampler check with every parameter frozen at the truth** (development dataset 1, 14 sweeps): imputed
  suppressed alarms per type about 2,200 / 2,430 / 1,700 against the true 2,301 / 2,440 / 1,655; realised
  fractions recovered within 0.02 (0.33 / 0.40 / 0.396 against 0.35 / 0.422 / 0.411; the small shortfall is
  the alarms lost in outages, whose children the model reads as background).
- **Determinism**: two runs of the reference on the same data give byte-identical output (the lockout-window
  sweep runs in parallel over shifts, each shift with its own fixed seed).
- **Controls** (`control_results.json`, real verifier image, 2 CPUs / 4096 MB, Harbor reward precedence): all 26 as expected, no reward.json left (README table). Graded from WSL in two parallel streams while the calibration was running (machine fully loaded):
  the reference took 1178 s for all six hidden sets (196 s per set on average, limit 600 s per run).
- **Exit-path isolation** (`isolation_check.txt`): ALL PASS (ok, crash, no output, invalid JSON, timeout).
- **Regeneration**: `python3 /tests/generate_data.py /tmp/regen` in the verifier image reproduces all 24 hidden
  files and ground_truth.json byte for byte (sha256 3319f2347f7de593f1a00a413e62cc41a9486d2a3fa2d070d9bf769e257e23e4).
- **Robustness fixes during calibration** (they act only when a non-finite value occurs; the reference's output on
  development dataset 1 is byte-identical before and after): the
  level log-sd estimate is floored at 0.05 (a one-level-per-shift control collapsed it to 0 and divided by
  zero), and a lockout-window proposal with a non-finite intensity bound keeps the old content. The
  reference and comparator controls were graded before these two guards; the Harbor oracle run used the final code.
- **Harbor** (local Docker): oracle reward 1.0, 0 exceptions (25 min 16 s including solve.sh on the three development datasets, machine loaded; final code); nop reward 0.0.
