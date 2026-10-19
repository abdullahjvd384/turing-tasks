# Run records (#382838)

## 2026-10-19, v5 (two reporting routes + reporting window [S, T]; tolerances 0.20 / 0.55; package allowlist)

- Generator reproduction inside the verifier image (`regen.sh`): all 12 hidden files and `ground_truth.json`
  identical (sha256 d66be18bda186c42057b317ea40f710e6cfe9f932ddf9f103701999e6cfae8a6); numpy 1.26.4, scipy 1.13.1.
- Harbor oracle x1: reward 1.0, 0 exceptions (job 2026-10-19__06-09-23); Harbor nop: 0.0 (job 2026-10-19__06-20-19).
  One oracle trial instead of five, at the author's request (time).
- Design probe (`probe_v5.txt`): one replicate per hidden set, reference vs window/route traps.
- Controls: `control_results.json` (lane B records rebuilt from its run log after a shared-file race; first
  failures only). Earlier versions' records are kept in the author's repository.
