# Run records (#392708, spike-train-coupling-inference)

All on 2026-10-17 with the verifier as uploaded (#381730's final verifier: process-group kill, purge
of every runner-owned file and IPC object before and after each run, no pipes, output only on exit
status 0, seccomp no-network filter, `test_graded_offline`). Machine: Docker Desktop 29.8 in WSL2
(4 CPUs), shared with the calibration, so times are pessimistic.

- **Exit-path isolation check** (`isolation_check.py`, log `isolation_check.txt`): ok / crash /
  no output / invalid JSON / timeout all leave 0 live runner processes, 0 runner-owned files
  anywhere and 0 IPC objects; only the ok path yields output. ALL PASS.
- **Network block check** (`network_probe_estimator.py`, log `network_block_check.txt`): verifier
  image run WITH internet (the container reaches 1.1.1.1:443); the probe estimator's sockets are
  refused, its HTTPS request fails, `test_graded_offline` PASSED; reward 0 (the probe exits 1).
- **Offline oracle check** (`offline_check.sh`): agent image builds (86 s); `/root/estimator` empty
  before solve; the leak search finds no solution, ground truth, hidden data or generator (only the
  system directory `/usr/lib/apt/solvers`); `solve.sh` with `--network none`, 2 CPUs, 4096 MB: exit 0
  (457 s while the calibration ran); development estimates within 0.06 of the generating values.
- **Regeneration**: `python3 /tests/generate_data.py /tmp/regen` in the verifier image reproduces all
  18 hidden files and `ground_truth.json` byte for byte (sha256 `df5567ea827b…9056ad8b`, numpy 1.26.4).
- **Controls** (`run_controls.py`, 2 CPUs / 4096 MB, Harbor reward emulation): all 18 as expected
  (`control_results.json`): `oracle`, `hmm_coarse`, `lgcp_ar1`, `lingering_process`, `state_carry` = 1;
  `nop`, `needs_network`, `crash_after_output`, `blocks_re15`, `fixed_effects`, `session_level`,
  `const`, `poisson_only`, `fixed_answer`, `read_truth`, `symlink_truth`, `write_reward`,
  `reward_daemon` = 0; no `reward.json` left. Not run (author: time; the verifier code that they
  test is identical to #381730's, where they passed): `extra_key`, `string_numbers`, `blocks_re5`,
  `shared_profile`.
- **Harbor nop** (harbor 0.24.0): reward 0, no exception (job 2026-10-17__16-07-12).
- **Calibration** (`calibrate.py`, 4 replicates per hidden set): see `calibration_table.txt`.
- **Identifiability** (`identifiability.py --restrict 420 2 --kernel-bounds --fast`): 79 shifts,
  closest alternative 0.7 nats, median 14.1, one shift with no admissible alternative.
