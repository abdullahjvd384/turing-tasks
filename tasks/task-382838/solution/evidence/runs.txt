# Run records (#382838)

## 2026-10-17 (final verifier, tolerances 0.20 / 0.40, final instruction)

- Generator reproduction inside the verifier image (`regen.sh`): all 12 hidden files and
  `ground_truth.json` identical (sha256 a5e9762d8c0f371750b4891f14888747edeb58b2016d20a0649a54c516f11991);
  numpy 1.26.4, scipy 1.13.1.
- Harbor oracle x5: reward 1.0 in 5 of 5 trials, 0 exceptions (job 2026-10-17__17-33-01; runtime 1 h 2 min
  on a shared machine).
- Harbor nop: reward 0.0 (job 2026-10-17__18-34-53).
- Controls (`control_results.json`): all 25 as expected (two informational), none left a `reward.json`.
- Exit-path isolation check: all five paths clean (`isolation_check.txt`).
