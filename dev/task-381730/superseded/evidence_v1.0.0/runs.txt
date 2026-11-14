# Run records (v5)

## Re-verification after L2 review #459733 (2026-10-17): new verifier isolation

The verifier now kills the program's whole process group and every runner process, and deletes
every runner-owned file anywhere and its System V IPC objects, before and after each run, on
every exit path; output counts only on exit status 0; no pipes. Machine: Docker Desktop 29.8 in
WSL2 (4 CPUs, 3 GB for the Docker VM), shared with other jobs, so times are pessimistic.

- **Exit-path isolation check** (`isolation_check.py`, log `isolation_check.txt`): the verifier's
  own `_run` on hidden_1 with a probe that leaves files in `/tmp`, `/var/tmp`, `/dev/shm` and next
  to its working directory, a SysV segment, a same-group child ignoring SIGTERM and a detached
  process. ok / crash / no output / invalid JSON / timeout (limit shortened to 20 s): 0 live
  runner processes, 0 runner-owned files anywhere, 0 IPC objects after every path; only the ok
  path yields output. ALL PASS.
- **Controls** (`run_controls.py`, 2 CPUs / 4 GB, Harbor reward emulation): **all 21 as
  expected** (`control_results.json`). New: `state_carry` = 1 (no state of an earlier run was
  visible to any later run), `crash_after_output` = 0 (24 of 25 checks failed: "exited with
  status 1; output ignored"). Reference 1 (6 datasets in 1098 s), `hmm_coarse` 1, `lgcp_ar1` 1,
  `lingering_process` 1; every negative control and exploit 0; no `reward.json` left.
- **Harbor** (harbor 0.24.0, run from `~/hawkes-runs`): oracle ×1 **reward 1.0** (job
  2026-10-17__08-49-00, 12 min 12 s), nop **reward 0.0** (job 2026-10-17__09-01-40, 1 min 10 s);
  each job wrote only `reward.txt`, no `reward.json`.

**No-network filter (added after the auto review of 2026-10-17, Coverage FAIL).** A Harbor run
showed the separate verifier container has internet access despite `network_mode = "no-network"`
(a first design that aborted grading when the network was reachable made Harbor's oracle score 0,
RewardFileNotFoundError, job 2026-10-17__09-52-28; replaced). Every launched program now gets a
seccomp filter refusing IPv4/IPv6 sockets. With it: exit-path isolation check ALL PASS
(`isolation_check.txt`); network block check in the image run WITH internet (`network_block_check.txt`):
the container itself reaches 1.1.1.1:443, the probe estimator's AF_INET/AF_INET6 sockets are
refused (EACCES), its HTTPS request fails, AF_UNIX and numba parallel work, `test_graded_offline`
PASSED; controls `needs_network` 0 (24 of 26 failed), `nop` 0, **`oracle` 1 (0 of 26 failed, 410 s for six datasets)**. After the auto review of the same day (Execution contract check 4: io_uring restriction not stated), 32-bit system calls fail with EACCES instead of killing the process, the instruction states every restriction of the filter, and the network block check was repeated (PASSED). The remaining controls and the
Harbor runs above were graded before the filter was added (the filter only refuses sockets,
which none of them uses); not re-run at the author's request.

The sections below are the 2026-10-10 records of the earlier verifier.

Run on local Docker (Docker Desktop 29.8, WSL2 Ubuntu 24.04, harbor 0.24.0) on 2026-10-10, after
the v5 change (hidden persistent activity-level process, HMM reference, stated tolerances). The
machine was shared with other jobs (controls, other sessions) during the Harbor run, so the
times below are pessimistic; the quiet-machine timings are in the last section.

## Harbor oracle ×5 (`harbor run -p <task> -a oracle -k 5 -n 1`, job 2026-10-10__14-08-31)

| Trial | Reward | Environment (s) | Oracle (s) | Verifier (s) |
|---|---|---|---|---|
| 1 | 1.0 | 250 | 277 | 770 |
| 2 | 1.0 | 54 | 196 | 1350 |
| 3 | 1.0 | 52 | 257 | 746 |
| 4 | 1.0 | 154 | 652 | 1390 |
| 5 | 1.0 | 301 | 782 | 1540 |

Mean reward 1.000 (5/5), 0 exceptions, 2 h 35 min wall time (one trial at a time, the controls
running alongside). Every trial's verifier directory holds `ctrf.json`, `reward.txt`,
`test-stdout.txt` only (no `reward.json`).

How the measured times compare with the budgets:

- `[agent].timeout_sec = 18000` is more than 20× the slowest oracle run (782 s, under load).
- `[verifier].timeout_sec = 4200` is 2.7× the slowest verifier run (1,540 s, under load); it is
  sized for 6 calls at the 600 s per-call cap.

## Harbor nop (`harbor run -p <task> -a nop`, job 2026-10-10__16-55-46)

Reward 0.0, 0 exceptions, 1 min 47 s. The verifier directory holds `reward.txt`, `ctrf.json`,
`test-stdout.txt` (no `reward.json`). (A first nop attempt at 16:51 did not start: Harbor's
10-s `docker info` preflight timed out while Docker Desktop was busy; re-run after warming
Docker up.)

## Offline oracle (no network)

`docker build` of `environment/` 108 s. Leak check inside the agent image with
`--network none`: `/root/estimator` empty, no `solve*`, `ground_truth*`, `hidden_*`,
`dev_truth*` or `generate_data*` anywhere outside system libraries. `solve.sh` with
`--network none --cpus 2 --memory 4096m` and the solution mounted read-only: exit 0, all three
development datasets estimated (666 s under load).

## Reference runtime at the grading limits (quiet machine)

`docker run --network none --cpus 2 --memory 4096m` on the verifier image, the reference on the
largest hidden sets: hidden_4 (32,408 events) **94 s**, hidden_6 (23,926) 69 s, hidden_1
(20,869) 52 s, against the 600 s per-run limit.

## Controls (`run_controls.py`, 2 CPUs / 4 GB, Harbor reward emulation)

All 19 as expected (`control_results.json`): reference, `hmm_coarse`, `lgcp_ar1`,
`lingering_process` = 1; `nop`, `blocks_re15`, `blocks_re5`, `fixed_effects`, `session_level`,
`shared_profile`, `const`, `poisson_only`, `fixed_answer`, `read_truth`, `write_reward`,
`reward_daemon`, `symlink_truth`, `extra_key`, `string_numbers` = 0; no control left a
`reward.json`.
