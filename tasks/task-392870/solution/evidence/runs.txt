# Run records (#392870)

## 2026-10-19 (v2: reporting-route ticket delays; final verifier, tolerances 0.25 / 0.40, final instruction)

- Generator reproduction inside the verifier image (`regen.sh`): all 12 hidden files and
  `ground_truth.json` identical (sha256 a5e9762d8c0f371750b4891f14888747edeb58b2016d20a0649a54c516f11991; the
  dormancy truths are unchanged from v1, the ticket files are new); numpy 1.26.4, scipy 1.13.1.
- Harbor oracle x5: reward 1.0 in 5 of 5 trials, 0 exceptions (job 2026-10-19__00-27-55).
- Harbor nop: reward 0.0 (job 2026-10-19__01-10-44).
- Exit-path isolation check: all five paths clean (`isolation_check.txt`).
- Controls (`control_results.json`): see the README controls table.

## Superseded: v1

## 2026-10-18 (final verifier, tolerances 0.20 / 0.40, final instruction)

- Generator reproduction inside the verifier image (`regen.sh`): all 12 hidden files and
  `ground_truth.json` identical (sha256 a5e9762d8c0f371750b4891f14888747edeb58b2016d20a0649a54c516f11991); numpy 1.26.4, scipy 1.13.1.
- Harbor oracle x5: reward 1.0 in 5 of 5 trials, 0 exceptions (job 2026-10-18__04-14-55).
- Harbor nop: reward 0.0 (job 2026-10-18__04-32-34).
- Controls (`control_results.json`): all 26 as expected (three informational), none left a `reward.json`.
- Exit-path isolation check: all five paths clean (`isolation_check.txt`).
