# Run records (#393448, alarm-lockout-cascades), 2026-10-20, final version 2026-10-30

- **Calibration** (3 replicates x 6 hidden sets, fresh seeds; `calibration_runs.jsonl`, `calibration_table.md`):
  reference 18/18, 3/3 joint (worst 0.076 / 0.097 / 0.101); independent MMPP comparator 18/18, 3/3 joint
  (0.084 / 0.058 / 0.077). Tolerance rule: smallest multiple of 0.01 >= 1.25 x worst correct-estimator error:
  A 1.25 x 0.0838 = 0.1047 -> 0.11; rho 1.25 x 0.0973 = 0.1217 -> 0.13; f 1.25 x 0.1014 = 0.1268 -> 0.13.
  Shortcut estimators: see `calibration_table.md`.
- **Reference on the six shipped hidden sets** (final code, real verifier, 2026-10-30; identical in all five runs,
  `final_validation.txt`): hidden_1 0.046 / 0.019 / 0.049, hidden_2 0.085 / 0.083 / 0.055, hidden_3 0.050 / 0.014 / 0.032,
  hidden_4 0.058 / 0.025 / 0.073, hidden_5 0.038 / 0.006 / 0.038, hidden_6 0.072 / 0.036 / 0.065 (max |A| error / |rho| error / max f error).
- **Sampler check with every parameter frozen at the truth** (development dataset 1, 14 sweeps): imputed
  suppressed alarms per type about 2,200 / 2,430 / 1,700 against the true 2,301 / 2,440 / 1,655; realised
  fractions recovered within 0.02 (0.33 / 0.40 / 0.396 against 0.35 / 0.422 / 0.411). Outage parents explain at
  most 0.002 of the shortfall: only 15 of the 11,010 recorded alarms have a parent in an outage (`outage_facts.txt`).
- **Determinism**: two runs of the reference on the same data give byte-identical output (the lockout-window
  sweep runs in parallel over shifts, each shift with its own fixed seed); five verifier runs of the final
  version on the same artifact give byte-identical `diagnostics.json` (`final_validation.txt`, `determinism/`).
- **Controls** (`control_results.json`, real verifier image, 2 CPUs / 4096 MB, Harbor reward precedence): all 28
  re-graded with the final code and verifier on 2026-10-30, all as expected, no reward.json left (README table,
  `final_validation.txt`). (First version, 2026-10-20: 26 controls, graded while the calibration was running;
  the reference then took 196 s per hidden set on average, limit 600 s per run.)
- **Exit-path isolation** (`isolation_check.txt`): ALL PASS (ok, crash, no output, invalid JSON, timeout).
- **Regeneration**: `python3 /tests/generate_data.py /tmp/regen` in the verifier image reproduces all 24 hidden
  files and ground_truth.json byte for byte (sha256 3319f2347f7de593f1a00a413e62cc41a9486d2a3fa2d070d9bf769e257e23e4).
- **Robustness fixes during calibration** (they act only when a non-finite value occurs; the reference's output on
  development dataset 1 is byte-identical before and after): the
  level log-sd estimate is floored at 0.05 (a one-level-per-shift control collapsed it to 0 and divided by
  zero), and a lockout-window proposal with a non-finite intensity bound keeps the old content. The
  reference and comparator controls of 2026-10-20 were graded before these two guards; on 2026-10-30 every
  control, both correct alternatives and the reference (five verifier runs) were graded again with the final
  code and verifier (`final_validation.txt`).
- **Harbor** (local Docker, 2026-10-20, v1.0 verifier): oracle reward 1.0, 0 exceptions (25 min 16 s including solve.sh on the three development datasets, machine loaded); nop reward 0.0.
- **Final version (2026-10-30)**: offline oracle run, five verifier runs on the identical oracle artifact, both correct
  alternatives, reward fault probes, isolation and regeneration in `final_validation.txt`.
