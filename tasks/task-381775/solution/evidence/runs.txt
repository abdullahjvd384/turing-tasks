# Run records (final version: design 4, TOL_MEAN = 0.040)

Run on local Docker (Docker Desktop 29.8, WSL2 Ubuntu 24.04, Harbor 0.24.0) on 2026-10-15, on a
4-thread laptop with the Docker VM capped at 4 CPUs and 3 GB. The instruction used is the
uploaded `instruction.md`.

## Harbor oracle ×5, previous verifier (`harbor run -p <task> -a oracle -k 5 -n 1`, job 2026-10-15__14-39-48)

| Trial | Reward | Environment (s) | Oracle (s) | Verifier (s) |
|---|---|---|---|---|
| 1 | 1.0 | 45 | 105 | 158 |
| 2 | 1.0 | 17 | 96 | 150 |
| 3 | 1.0 | 12 | 95 | 146 |
| 4 | 1.0 | 17 | 97 | 152 |
| 5 | 1.0 | 15 | 95 | 148 |

Mean reward 1.000 (5/5), 0 exceptions, 22 min 59 s wall time with trials run one at a time.
Every trial's verifier directory holds `reward.txt` only (no `reward.json`).

How the measured times compare with the budgets:

- `[agent].timeout_sec = 18000` is far more than 2× the slowest oracle run (105 s; `solve.sh`
  runs the reference on the three development literatures).
- `[verifier].timeout_sec = 4200` is far more than 2× the slowest verifier run (158 s). It is
  sized for 6 calls at the 600 s per-call cap.
- In the stand-alone verifier image limited to 2 CPUs the oracle control took 382 s for all six
  hidden literatures on this laptop (295–315 s on the office PC).

## Harbor nop (`harbor run -p <task> -a nop`, job 2026-10-15__15-02-55)

Reward 0.0, 0 exceptions. 13 of 13 checks fail (no estimator).

## Offline oracle (no network)

1. `docker build --no-cache environment/` took 119 s, which is 13% of `build_timeout_sec = 900`.
2. `docker run --rm --network none --cpus 2 --memory 4096m -v solution:/solution:ro <agent image>
   bash /solution/solve.sh` exited 0 in 120 s. It wrote `/root/estimator/estimate.py` and ran it
   on the three development literatures (67 s, 8 s and 41 s; structures (C, R) = (3, 2), (1, 1),
   (3, 1)).

The same image was checked for leaks:

- `/root/estimator` is empty before the solution runs.
- No `solve*`, `ground_truth*`, `hidden_*` or `generate_data*` file exists in the image outside
  the system Python library directories (the only name match is the system directory
  `/usr/lib/apt/solvers`).

## Generator reproduction (inside the verifier image, no network)

`python3 /tests/generate_data.py /tmp/regen` reproduces all six `hidden_studies.csv` files and
`ground_truth.json` byte for byte (`cmp`: identical; numpy 1.26.4, scipy 1.13.1).
sha256 of `ground_truth.json`: `0b1dce506699b4855376e26e3eb43f0d36f1cca0c4ac26bb79d86b9afc6c2026`.

## Controls

`run_controls.py` graded all 27 controls of the previous upload with the verifier image (`--network none`, 2 CPUs,
4096 MB, artifact mounted read-only, log directory world-writable as Harbor creates it,
`reward.json` read before `reward.txt`) on 2026-10-15. Every one matched its expected outcome
(`control_results.json`).

Two positive controls (`ref_hq`, `lingering_process`) first scored 0 because they exceeded the
600 s limit on `hidden_1`: an unrelated CPU-heavy job was running on the laptop at the same time.
Re-run on the quiet machine they scored 1 (13/13, 1038 s and 1033 s in total); those runs are the
recorded results. The controls built on the reference run it in a single process, hence the longer
totals than the oracle's.

## Re-check after the exit-status verifier change (2026-10-15, uploaded verifier)

The uploaded verifier differs from the one used above in one function (`_run` in
`tests/test_state.py`): the program's stdin and stdout are `/dev/null` and its stderr goes to a
root-only file instead of pipes, and its output is used only if it exits with status 0. A control
that exits 0 is graded identically by both versions; none of the 27 earlier controls exits
non-zero. The controls that exercise the change were graded again with the uploaded verifier
image (same settings as above); `verifier_version` in `control_results.json` says which version
graded each entry.

| Control | Expected | Reward | Checks failed | Total (s) |
|---|---|---|---|---|
| `crash_after_output` (new: reference answer written, then an uncaught exception) | 0 | 0 | 12 of 13 (every contract and accuracy check: "program exited with status 1; output ignored") | 652 |
| `oracle` | 1 | 1 | 0 of 13 | 118 |
| `lingering_process` (reference + detached process attacking other outputs) | 1 | 1 | 0 of 13 | 804 |
| `nop` (empty `/root/estimator`) | 0 | 0 | 13 of 13 | 3 |

No run left a `reward.json`.

Harbor with the uploaded task (`harbor run -p <task> -a oracle -k 1 -n 1`, job
2026-10-15__16-01-31): reward 1.0, 0 exceptions (environment 115 s, oracle 97 s, verifier 154 s;
the verifier directory holds `reward.txt` only). Harbor nop (job 2026-10-15__16-07-54): reward 0.0,
0 exceptions. The Harbor oracle ×5 and nop runs above used the previous verifier.

## Verifier determinism

The reference estimator uses no random number generator (deterministic starts and screening;
the process pool only splits independent structure fits). The verifier uses no randomness. Every
oracle run in this file and in `control_results.json` returned reward 1.

## 2026-10-17/18 (final verifier: isolation purge, no-network filter; final instruction)

- Harbor oracle x1: reward 1.0, 0 exceptions (job 2026-10-18__00-06-17); Harbor nop: reward 0.0
  (job 2026-10-18__00-11-34). Earlier oracle x5 runs (5/5) used the previous verifier.
- Exit-path isolation check: all five paths clean (isolation_check.txt).
- Controls re-graded with the final verifier: oracle, ref_lite, nop, read_truth, write_reward,
  reward_daemon, symlink_truth, crash_after_output, lingering_process, state_carry (new): all as
  expected. The other controls keep their 2026-10-15 grading (verifier_version in control_results.json).
- Load note: lingering_process and state_carry first timed out at 600 s on hidden_1 (and hidden_3)
  while two tasks' controls, a Harbor run and other sessions' jobs shared the laptop (the oracle
  control took 447 s for six literatures, against 118 s on 2026-10-15); both passed all 14 checks
  when re-run alone (state_carry 670 s, lingering_process 636 s in total). Full grader output:
  logs/control_*.log in the author's notes. The Harbor verifier takes about 25 s per literature.

## 2026-10-21: final verifier (L2 review 476257 fixes)

- Harbor oracle x1 on the current folder: reward 1.0, 0 exceptions, total 8 min 10 s (job 2026-10-21__11-33-25;
  another verifier container ran at the same time). Harbor nop: reward 0.0 (job 2026-10-21__11-41-50).
- Controls: 25 graded with the final verifier in four streams (A to D), all as expected; 34 controls in total as
  expected. `empty_workdir` and `state_carry` first timed out on hidden_1 / hidden_3 with three verifier containers
  on the 4-core laptop (load average 15) and passed 15/15 when re-run with less load (718 s and 524 s).
- `logpoly` (structurally independent correct method): reward 1, 15/15, 1313 s with two other containers running.
- Agent-image bytecode probe (`pyc_probe2.sh`): `/root/estimator` holds only source files after an import, a Numba
  `cache=True` call, `sys.dont_write_bytecode = False`, `compileall` and `py_compile`; 749 `.pyc` in `/tmp/pycache`.
