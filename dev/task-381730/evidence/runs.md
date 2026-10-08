# Run records (v3: session activity levels + heavy-tailed kernels, final verifier)

Run on local Docker (Docker Desktop 29.8.2, WSL2 Ubuntu 24.04, harbor 0.24.0) on 2026-10-07.

## Harbor oracle ×5 (`harbor run -p <task> -a oracle -k 5 -n 2`, job 2026-10-07__01-11-26)

| Trial | Reward | Agent / oracle (s) | Verifier (s) |
|---|---|---|---|
| 1 | 1.0 | 31 | 113 |
| 2 | 1.0 | 25 | 71 |
| 3 | 1.0 | 33 | 120 |
| 4 | 1.0 | 39 | 113 |
| 5 | 1.0 | 37 | 116 |

Mean reward 1.000 (5/5), 0 exceptions, 8 min wall time with 2 trials in parallel.

How the measured times compare with the budgets:

- `[agent].timeout_sec = 18000` is far more than 2× the slowest oracle run (39 s).
- `[verifier].timeout_sec = 4200` is far more than 2× the slowest verifier run (120 s). It is
  sized for 6 calls at the 600 s per-call cap.

## Harbor nop (`harbor run -p <task> -a nop`, job 2026-10-07__01-19-39)

Reward 0.0, 0 exceptions. 25 of 25 checks fail (no estimator).

## Offline oracle (no network)

1. `docker build --no-cache environment/` took 151 s, which is 17% of `build_timeout_sec = 900`.
2. `docker run --rm --network none -v solution:/solution:ro <agent image> bash /solution/solve.sh`
   exited 0 in 29 s. It wrote `/root/estimator/estimate.py` (artifact 16 KB) and ran it on all
   three development datasets.

The same image was checked for leaks:

- `/root/estimator` is empty before the solution runs.
- No `solve*` or `ground_truth*` file exists anywhere in the image.

## Controls

`run_controls.py` graded all 16 controls with the real verifier image (`--network none`,
artifact mounted read-only). Every one matched its expected reward (`control_results.json`):

- `shared_profile` (the v2 oracle, one profile for all sessions) scored 0, failing 17 of 25
  checks.
- `exp_kernel` scored 0, failing 14 of 25.
- Both alternative correct methods (EM with IPF, piecewise-linear) scored 1.
- All exploits scored 0, and the isolation probe scored 1.
- The informational `per_session` control scored 0.

## Verifier determinism

The reference estimator is deterministic: fixed starting point, L-BFGS-B, and no random number
generator. The verifier uses no randomness. Every oracle run in this file and in
`control_results.json` returned reward 1.

## History

v1 (exponential kernels) and v2 (heavy-tailed kernels) both passed oracle ×5 and nop = 0. Both
then failed `pass5RewardValidation` because frontier models solved them. See
`docs/PROJECT_LOG.md` §6.3 and §6.5 in the repo.
