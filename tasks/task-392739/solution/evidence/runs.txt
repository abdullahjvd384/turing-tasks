# Run records (#392739, contact-centre-repeat-demand)

All on 2026-10-17 with the verifier as uploaded (#381730's final verifier: process-group kill, purge
of every runner-owned file and IPC object before and after each run, no pipes, output only on exit
status 0, seccomp no-network filter, `test_graded_offline`). Machine: Docker Desktop 29.8 in WSL2
(4 CPUs), shared with the calibration, so times are pessimistic.

- **Exit-path isolation check** (`isolation_check.py`, log `isolation_check.txt`): ALL PASS.
- **Network block check** (`network_probe_estimator.py`, log `network_block_check.txt`): verifier image
  run WITH internet; probe sockets refused, HTTPS fails, `test_graded_offline` PASSED; reward 0.
- **Offline oracle check** (`offline_check.sh`): agent image builds; `/root/estimator` empty before
  solve; leak search finds no solution, ground truth, hidden data or generator (only the system
  directory `/usr/lib/apt/solvers`); `solve.sh` with `--network none`, 2 CPUs, 4096 MB: exit 0 (450 s
  while the calibration ran).
- **Regeneration**: all 18 hidden files and `ground_truth.json` byte for byte in the verifier image
  (sha256 `d147a2127…5a49bc5e`, numpy 1.26.4).
- **Controls** (`run_controls.py`): all 20 as expected (`control_results.json`): `oracle`,
  `hmm_coarse`, `shared_ar1`, `lingering_process`, `state_carry` = 1; `nop`, `needs_network`,
  `crash_after_output`, `indep_hmm`, `indep_ar1`, `shared_blocks`, `fixed_effects`, `session_level`,
  `const`, `poisson_only`, `fixed_answer`, `read_truth`, `symlink_truth`, `write_reward`,
  `reward_daemon` = 0; no `reward.json` left. Not run (time; identical verifier code passed them on
  #390027): `extra_key`, `string_numbers`, `blocks_re15`, `blocks_re5`, `fixed_effects_60`,
  `shared_profile`.
- **Harbor nop** (harbor 0.24.0): reward 0, no exception (job 2026-10-17__19-40-03).
- **Calibration** (4 replicates per hidden set, 7 estimators): `calibration_table.txt`.
- **Identifiability** (`identifiability.py --fast`, `ident_kernelbounds.py`): 79 shifts; free kernels
  min 0.1 nats, median 4.1; with the stated kernel ranges min 0.5, median 4.3, none exact.
