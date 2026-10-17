# Run records (#390027, hawkes-shared-activity-branching)

All on 2026-10-17 with the current verifier (the #381730 verifier after L2 review #459733 and the
auto reviews of the same day: process-group kill, purge of every runner-owned file and IPC object
before and after each run, no pipes, output only on exit status 0, seccomp no-network filter,
`test_graded_offline`). Machine: Docker Desktop 29.8 in WSL2 (4 CPUs), shared with other jobs.

- **Exit-path isolation check** (`isolation_check.py`, log `isolation_check.txt`): ok / crash /
  no output / invalid JSON / timeout all leave 0 live runner processes, 0 runner-owned files
  anywhere and 0 IPC objects; only the ok path yields output. ALL PASS.
- **Network block check** (`network_probe_estimator.py`, log `network_block_check.txt`): verifier
  image run WITH internet (the container reaches 1.1.1.1:443); the probe estimator's sockets are
  refused, its HTTPS request fails, `test_graded_offline` PASSED; reward 0 (the probe exits 1).
- **Offline oracle check** (`offline_check.sh`): agent image builds (12 s, cached layers); before
  solve `/root/estimator` is empty; the leak search finds no solution, ground truth, hidden data or
  generator (only the system directory `/usr/lib/apt/solvers`); `solve.sh` with `--network none`,
  2 CPUs, 4096 MB: exit 0 in 217 s, estimates on the three development sets close to the
  generating values.
- **Regeneration**: `python3 /tests/generate_data.py /tmp/regen` in the verifier image reproduces
  all 18 hidden files and `ground_truth.json` byte for byte (sha256 `218ea9001eb0…5e501`, numpy 1.26.4).
- **Controls with the current verifier** (`run_controls.py`, 2 CPUs / 4096 MB, Harbor reward
  emulation): `oracle` 1 (0 of 26 failed, 541 s for six sets), `needs_network` 0 (24 of 26 failed),
  `nop` 0 (25 of 26), `crash_after_output` 0 (24 of 26).
- **Harbor nop** (harbor 0.24.0, migrated `task.toml`): reward 0, no exception (job 2026-10-17__11-21-45).
- Not re-run with the current verifier (author's decision, time): `hmm_coarse`, `shared_ar1`,
  `lingering_process`, `state_carry` and the negative controls (graded 2026-10-16 by the earlier
  verifier, all as expected); Harbor oracle.
