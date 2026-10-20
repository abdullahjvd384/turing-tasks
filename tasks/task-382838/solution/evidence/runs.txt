# Run records (#382838)

## 2026-10-20, v6b (hidden_1 regenerated: latency with a right shoulder; everything else as v6)

- Harbor oracle x1: reward 1.0, 0 exceptions, 17 min 37 s for the whole trial on a laptop also running two
  verifier controls (job 2026-10-20__04-49-22); Harbor nop: 0.0 (job 2026-10-20__05-08-35).
- Generator reproduction inside the verifier image (`regen.sh`): all 12 hidden files and `ground_truth.json`
  identical (sha256 of ground_truth.json 5d6085d1d3fd8eb284da9767025a2eea85776e9ea78b9955737e56388d0898fa);
  numpy 1.26.4, scipy 1.13.1. hidden_2..6 and the development files are byte-identical to v6.
- Finite-sample identifiability: hidden_1 rerun on its final file (boundary differences 6.48 / 8.87 for q95,
  16.55 / 10.58 for the median); the other files unchanged; ALL FILES PASS, smallest difference 3.70
  (`profile_quantiles.txt`).
- Calibration: hidden_1 refitted (5 reference fits, worst q95 error 0.353; 1 independent fit); the other files'
  v6 fits unchanged (`calibration_runs.jsonl`).
- Controls re-graded on the final files: reference, independent method, isolation probe (`state_carry`),
  `cond_aic`, `right_only`, `model_opus`; every other control keeps its v6 grade because it fails a check on a
  file that did not change (`control_results.json`, column "Graded on").

## 2026-10-19, v6 (washdown-time exposure + six-day intake/dispatch profile; tolerances 0.30 / 0.50)

- Harbor oracle x1: reward 1.0, 0 exceptions, 5 min 17 s for the whole trial (job 2026-10-19__18-02-38);
  Harbor nop: 0.0 (job 2026-10-19__18-07-54). One oracle trial, at the author's request (time).
- Generator reproduction (`tests/generate_data.py`, numpy 1.26.4, scipy 1.13.1): the 12 hidden files, the 6
  development files and `ground_truth.json` byte-identical (sha256 of ground_truth.json
  d66be18bda186c42057b317ea40f710e6cfe9f932ddf9f103701999e6cfae8a6).
- Run isolation on every exit path in the final verifier image: ALL PASS (`isolation_check.txt`).
- Finite-sample identifiability on the final hidden files: ALL FILES PASS, smallest boundary difference 3.70
  (`profile_quantiles.txt`).
- Calibration: 30 reference fits and 6 independent-method fits (`calibration_runs.jsonl`); controls on the
  final files (`control_results.json`).

## 2026-10-19, v5 (two reporting routes + reporting window [S, T]; tolerances 0.20 / 0.55; package allowlist)

- Generator reproduction inside the verifier image (`regen.sh`): all 12 hidden files and `ground_truth.json`
  identical (sha256 d66be18bda186c42057b317ea40f710e6cfe9f932ddf9f103701999e6cfae8a6); numpy 1.26.4, scipy 1.13.1.
- Harbor oracle x1: reward 1.0, 0 exceptions (job 2026-10-19__06-09-23); Harbor nop: 0.0 (job 2026-10-19__06-20-19).
  One oracle trial instead of five, at the author's request (time).
- Design probe (`probe_v5.txt`): one replicate per hidden set, reference vs window/route traps.
- Controls: `control_results.json` (lane B records rebuilt from its run log after a shared-file race; first
  failures only). Earlier versions' records are kept in the author's repository.
