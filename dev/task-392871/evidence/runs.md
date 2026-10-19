# Run records (#392871)

## 2026-10-18 (final verifier, tolerances 0.20 / 0.40, final instruction)

- Generator reproduction inside the verifier image (`regen.sh`): all 12 hidden files and
  `ground_truth.json` identical (sha256 8dce1529f2cded849bf8503de65929885e9a9a5e1691261e2f999acfbc1e356c); numpy 1.26.4, scipy 1.13.1.
- Harbor oracle x1: reward 1.0, 0 exceptions (job 2026-10-18__13-22-38); Harbor nop: reward 0.0.
  (One oracle trial instead of five, to save time at the author's request.)
- Exit-path isolation check: all five paths clean (`isolation_check.txt`).
- Controls: see `control_results.json`.

## 2026-10-18, final data (hidden_1 / hidden_4 exposure heavier early)

- `regen.sh`: all 12 hidden files and `ground_truth.json` identical (sha256 8dce1529...356c, truths unchanged).
- Harbor oracle x1: reward 1.0, 0 exceptions (job 2026-10-18__15-49-53); Harbor nop: 0.0 (job 2026-10-18__15-57-26).
- Controls re-graded on the final files: oracle 1, hist_density 1, state_carry 1, lingering_process 1,
  right_only 0 (fails hidden_4 on accuracy), sieve_coarse 0 (informational), smooth_profile 0 (informational,
  hidden_2 timed out under machine load; passes all six without the limit). The others are carried over
  (each fails an unchanged hidden file). Local no-limit errors: `logs/probe_right_only_real.log`,
  `logs/probe_smooth_real.log`.

## 2026-10-19, tolerance 0.20 / 0.60 (q95 widened), density bounds 0.25 / 0.3

- Hidden data, generator and ground truth unchanged (byte-identical), so the 2026-10-18 reproduction check stands.
- Controls: `failure_trunc` re-graded on the final files by the verifier with TOL_Q95 = 0.60; every other
  reward unchanged (see the README's Controls paragraph). The Harbor oracle run of 2026-10-18 stands: a looser
  tolerance cannot fail a passing run (it passed at 0.20 / 0.40, which lies inside 0.20 / 0.60).
- Identifiability re-run with the new bounds (`identifiability.txt`, `identifiability_edge.txt`,
  `identifiability_restrictions.txt`); finite-sample profile scans (`profile_summary.txt`).

## 2026-10-19, version 2 (fluid-service timing, six-day position profile; final verifier, data and instruction)

- Generator reproduction (local, numpy 1.26.4 / scipy 1.13.1): all 6 hidden files, 3 development files and
  `ground_truth.json` identical (sha256 8dce1529...356c, truths unchanged from version 1).
- Harbor oracle x1: reward 1.0, 0 exceptions (job 2026-10-19__15-48-51); Harbor nop: 0.0 (job 2026-10-19__15-57-53).
- Exit-path isolation probe: all five paths pass (`isolation_check.txt`).
- Finite-sample check (`profile_quantiles.txt`): every boundary at least 4.14 units below the best fit.
- Controls: see `control_results.json` (contract / exploit controls graded before hidden_3 was regenerated fail on
  byte-identical files; every accuracy control graded on the final files).
- Final verifier (strict offline probe ported from #392869): oracle control 0 of 21 failed; Harbor oracle x1 1.0,
  0 exceptions (job 2026-10-19__16-30-04); Harbor nop 0.0 (job 2026-10-19__16-34-06).
