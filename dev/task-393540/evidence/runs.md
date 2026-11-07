# Earlier run records (#393540, sampled-error-cascades), 2026-10-20

The data, ground truth and tolerances below are those of the current version; the verifier has been changed since, so
the final-version results are in `alternatives_and_runs.txt` and `control_results.json`, not here. The reference's
errors listed below come from a run outside the verifier image and differ slightly from the verifier's.

The level process has three forms across the datasets (jump regimes: dev_1, hidden_2, hidden_3; log-OU diffusion:
dev_2, hidden_1, hidden_6; semi-Markov discrete values: dev_3, hidden_4, hidden_5).

- **Calibration** (3 replicates x 6 hidden sets, fresh seeds; `calibration_runs.jsonl`, `calibration_table.md`):
  reference 18/18, 3/3 joint (worst 0.093 / 0.071 / 0.095); independent MMPP comparator (free 14 x 14 transition
  matrix) 18/18, 3/3 joint (0.076 / 0.069 / 0.081). Tolerance rule: smallest multiple of 0.01 >= 1.25 x worst
  correct-estimator error: A 1.25 x 0.09305 = 0.1163 -> 0.12; rho 1.25 x 0.07137 = 0.0892 -> 0.09; f 1.25 x 0.09475 =
  0.1184 -> 0.12. Shortcut estimators: every one 0/3 joint (ignore 0/18 sets, rescale 0/18, one level per night
  0/18, rescale + one level 0/18, smoother 1 min 0/18, smoother 1.5 min 3/18: hidden_5 only).
- **Comparator revision**: the first MMPP comparator (one switching probability, learned jump distribution, no
  gradual moves, so its level model could not follow the gradual drift of the log-OU sets) reached 0.132 on rho and 0.146 on f on the log-OU sets (hidden_1, hidden_6), which would have set
  the tolerances to 0.12 / 0.17 / 0.19. It was replaced by the free-transition-matrix version above before any
  tolerance was fixed; its rows are kept as a record (`calibration_mmpp_switching_only.jsonl`, not shipped).
- **Reference on the six shipped hidden sets** (same code, local run): hidden_1 0.037 / +0.029 / 0.044,
  hidden_2 0.035 / +0.060 / 0.053, hidden_3 0.038 / -0.038 / 0.029, hidden_4 0.037 / -0.017 / 0.032,
  hidden_5 0.030 / +0.019 / 0.042, hidden_6 0.027 / -0.003 / 0.024 (max |A| error / signed rho error / max f error).
- **Determinism**: two runs of the reference on development dataset 1 give byte-identical output (sha256 1148c282...b594; the block sweep runs in parallel over nights, each night with its own fixed seed).
- **Controls** (then, earlier verifier; superseded by `control_results.json`; real verifier image with the final tolerances, 2 CPUs / 4096 MB, Harbor
  reward precedence): all 26 as expected, no reward.json left (README table); every crux control fails through accuracy checks, none through a timeout. First pass in four parallel streams; the reference, comparator and one-level-per-night controls hit the 600-s limit there because another task's verifier ran on the same machine (invalid runs, discarded) and were re-graded two at a time next to a Harbor run: the reference took 1598 s for all six hidden sets (266 s per set on average, limit 600 s per run).
- **Exit-path isolation** (`isolation_check.txt`): ALL PASS (ok, crash, no output, invalid JSON, timeout), in the
  verifier image built from the final `tests/`.
- **Regeneration**: `python3 /tests/generate_data.py /tmp/regen` in the verifier image reproduces all 24 hidden
  files, ground_truth.json and the development files byte for byte (sha256 of ground_truth.json
  6ebf807d4bc7b3d4248df6f083bbfe5631837e15e43c88a2e02c3443343c6160).
- **Harbor** (local Docker): oracle reward 1.0, 0 exceptions (28 min 22 s including solve.sh on the three development datasets; final code and tolerances); nop reward 0.0.
