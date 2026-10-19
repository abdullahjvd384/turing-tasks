# Run records (#382828)

## 2026-10-18 (final verifier, tolerances 0.25 / 0.40, final data and instruction)

- Generator reproduction inside the verifier image (`regen.sh`): all 12 hidden files and
  `ground_truth.json` identical (sha256 5da2f468151a2d1c48ec0f80def2ce4175df445303760232c5e47c2b1571e622);
  numpy 1.26.4, scipy 1.13.1.
- Harbor oracle x1: reward 1.0, 0 exceptions (job 2026-10-18__21-27-42; 47 min wall-clock while other jobs
  shared the 4-core machine). Harbor nop: reward 0.0 (job 2026-10-18__22-17-02).
- Exit-path isolation check: all five paths clean (`isolation_check.txt`).
- Controls: see `control_results.json` (real verifier image, two lanes in parallel; every result as
  expected).

## 2026-10-19, version 2 (irrigation timing, six-day position profile; final verifier, data and instruction)

- Generator reproduction (local, numpy 1.26.4 / scipy 1.13.1): all 6 hidden files, 3 development files and
  `ground_truth.json` identical (sha256 5da2f468...e622, truths unchanged from version 1).
- Harbor oracle x1: reward 1.0, 0 exceptions (job 2026-10-19__13-31-17, previous offline probe; job 2026-10-19__13-56-15 on the final verifier with the strict offline probe); Harbor nop: 0.0 (jobs 2026-10-19__13-48-57, 2026-10-19__14-00-10).
- Controls: see `control_results.json` (median tolerance 0.30 from the calibration rule; controls graded before the
  switch from 0.25 to 0.30 keep their reward: the expected-1 ones passed the tighter check, and each expected-0 one
  fails a check that 0.30 does not change, see `controls_real_errors.txt`).
- Offline test: `test_graded_offline` was tightened (strict NET_PROBE, exit status 0 required: every IPv4/IPv6/packet
  socket and io_uring refused with a permission error, AF_UNIX usable) after most controls had run; the check does
  not depend on the submission, and the reference graded on the final verifier passes it (0 of 21 failed).
- Final data (hidden_2 with more one-day stays): Harbor oracle x1 1.0, 0 exceptions (job 2026-10-19__16-26-23);
  Harbor nop 0.0 (job 2026-10-19__16-30-24); oracle, hist_density, isolation controls and informational variants
  re-graded on the final files (lane G); finite-sample check ALL FILES PASS (smallest 3.86 units).
