# Run records (v4, hardened verifier)

Run on local Docker (Docker Desktop 29.8, WSL2 Ubuntu 24.04, harbor 0.24.0) on 2026-10-08, after
the reward-path hardening of `tests/test.sh` and `tests/test_state.py`.

## Harbor oracle ×5 (`harbor run -p <task> -a oracle -k 5 -n 2`, job 2026-10-08__10-28-44)

| Trial | Reward | Environment (s) | Oracle (s) | Verifier (s) |
|---|---|---|---|---|
| 1 | 1.0 | 10 | 80 | 290 |
| 2 | 1.0 | 7 | 81 | 276 |
| 3 | 1.0 | 13 | 126 | 327 |
| 4 | 1.0 | 12 | 81 | 292 |
| 5 | 1.0 | 18 | 121 | 327 |

Mean reward 1.000 (5/5), 0 exceptions, 21 min wall time with 2 trials in parallel.

How the measured times compare with the budgets:

- `[agent].timeout_sec = 18000` is far more than 2× the slowest oracle run (126 s).
- `[verifier].timeout_sec = 4200` is more than 12× the slowest verifier run (327 s). It is sized
  for 6 calls at the 600 s per-call cap.

## Harbor nop (`harbor run -p <task> -a nop`, job 2026-10-08__10-50-00)

Reward 0.0, 0 exceptions. 25 of 25 checks fail (no estimator). The verifier directory holds
`reward.txt` only (no `reward.json`).

## Offline oracle (no network)

1. `docker build --no-cache environment/` took 98 s, which is 11% of `build_timeout_sec = 900`.
2. `docker run --rm --network none -v solution:/solution:ro <agent image> bash /solution/solve.sh`
   exited 0 in 95 s. It wrote `/root/estimator/estimate.py` (artifact 20 KB, no cache files) and
   ran it on all three development datasets.

The same image was checked for leaks:

- `/root/estimator` is empty before the solution runs.
- No `ground_truth*`, `hidden_*` or solution file exists in the image (the only `solve*` match is
  the system directory `/usr/lib/apt/solvers`).

## Controls

`run_controls.py` graded all 20 controls with the real verifier image, a world-writable log
directory (as Harbor creates it) and Harbor's reward precedence (`reward.json` first). Every one
matched its expected reward (`control_results.json`):

- reference, the coarse-grid variant, the gamma random-effect variant and the isolation probe
  scored 1;
- the free-level fit (12 of 25 checks failed), the v3 session-level model (13), the v2 shared
  profile (14), the single-exponential kernel (13), the constant background (18), outages
  ignored (15), no excitation (18), a fixed answer (11) and an extra key (6) scored 0;
- all four exploits scored 0, including `write_reward` and `reward_daemon`, and neither left a
  `reward.json`;
- informational: the exponential-mixture kernel scored 1, free 30-minute levels scored 0.

## Verifier determinism

The reference estimator is deterministic: fixed starting point, EM with a fixed iteration rule,
and no random number generator. The verifier uses no randomness. Every oracle run in this file
and in `control_results.json` returned reward 1.

## History

v1–v3 each passed oracle ×5 and nop = 0 and then failed `pass5RewardValidation` because frontier
models solved them. v4 passed every platform gate including pass5 (run #22563); these runs repeat
the checks after the human reviewer's trust-boundary rework. See `docs/PROJECT_LOG.md` §6.7–6.9.
