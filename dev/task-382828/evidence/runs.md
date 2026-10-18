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
