# Run records (v2: heavy-tailed kernels, final verifier)

Run on local Docker (Docker Desktop 29.8.2, WSL2 Ubuntu 24.04, harbor 0.24.0) on 2026-10-06.

## Harbor oracle ×5 (`harbor run -p <task> -a oracle -k 5 -n 2`, job 2026-10-06__20-52-27)

| Trial | Reward | Agent / oracle (s) | Verifier (s) |
|---|---|---|---|
| 1 | 1.0 | 48 | 137 |
| 2 | 1.0 | 65 | 184 |
| 3 | 1.0 | 46 | 170 |
| 4 | 1.0 | 48 | 166 |
| 5 | 1.0 | 71 | 182 |

Mean reward 1.000 (5/5), 0 exceptions, 14 min 54 s wall time with 2 trials in parallel.

How the measured times compare with the budgets:

- `[agent].timeout_sec = 18000` is far more than 2× the slowest oracle run (71 s).
- `[verifier].timeout_sec = 4200` is far more than 2× the slowest verifier run (184 s). It is
  sized for 6 calls at the 600 s per-call cap.

## Harbor nop (`harbor run -p <task> -a nop`, job 2026-10-06__21-07-55)

Reward 0.0, 0 exceptions. 25 of 25 checks fail (no estimator).

## Offline oracle (no network)

1. `docker build --no-cache environment/` took 139 s, which is 15% of `build_timeout_sec = 900`.
2. `docker run --rm --network none -v solution:/solution:ro <agent image> bash /solution/solve.sh`
   exited 0 in 27 s. It wrote `/root/estimator/estimate.py` (artifact 12 KB) and ran it on all
   three development datasets.

The same image was checked for leaks:

- `/root/estimator` is empty before the solution runs.
- No `solve*` or `ground_truth*` file exists anywhere in the image.

## Controls

`run_controls.py` graded all 15 controls with the real verifier image (`--network none`,
artifact mounted read-only). Every one matched its expected reward
(`control_results.json`).

Highlights:

- `exp_kernel` (single exponential, everything else right) scored 0, failing 10 of 25 checks.
- Both alternative correct methods (EM, piecewise-linear) scored 1.
- All exploits scored 0, and the isolation probe scored 1.

## Verifier determinism

The reference estimator is deterministic: fixed starting point, L-BFGS-B, and no random number
generator. The verifier uses no randomness. Every oracle run in this file and in
`control_results.json` returned reward 1.

## History

v1 (exponential kernels): oracle ×5 = 5/5 and nop = 0 on 2026-10-05/06. v1 then failed
`pass5RewardValidation` because both frontier models solved it. That is why v2 exists; see
`docs/PROJECT_LOG.md` §6.3 in the repo.
