# Run records (#392762, production-line-stop-cascades)

All on 2026-10-17/18 with the verifier as uploaded (TOL_K = 0.40, TOL_R = 0.07; #381730's final
isolation, purge, seccomp no-network filter and `test_graded_offline`). Machine: Docker Desktop
29.8 in WSL2 (4 CPUs), shared with other jobs.

- **Exit-path isolation check**: ALL PASS (`isolation_check.txt`).
- **Network block check** (verifier WITH internet): probe sockets refused, HTTPS fails,
  `test_graded_offline` PASSED (`network_block_check.txt`).
- **Offline oracle check**: agent image builds; no solution, ground truth, hidden data or generator in it
  (only `/usr/lib/apt/solvers`); `solve.sh` with `--network none`: exit 0.
- **Regeneration**: all 18 hidden files and `ground_truth.json` byte for byte (sha256 `08bcf9491a6c…a55bb65d`).
- **Calibration** (4 replicates × 6 hidden sets, 7 estimators; `calibration_table.txt`, raw fitted
  matrices in `calibration_runs.jsonl`): tolerance rule 1.25 × the worst error of the three correct
  estimators over 72 fits, rounded up (0.2951 → 0.40; 0.0488 → 0.07).
- **Controls on the final verifier** (`control_results.json`): all 20 as expected; no `reward.json` left.
- **Harbor nop**: reward 0, no exception (job 2026-10-18__01-01-35).
- **Identifiability** (67 shifts of the scored quantities): free kernels min 0.2 nats, median 3.8; with
  the stated kernel ranges min 0.9, none exact.
