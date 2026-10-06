# Run records (final verifier, TOL_H = 0.10)

Run on local Docker (Docker Desktop 29.8.2, WSL2 Ubuntu 24.04, harbor 0.24.0; the Docker VM is
capped at 2 CPUs / 3 GB) on 2026-10-07.

## Harbor oracle ×5 (`harbor run -p <task> -a oracle -k 5 -n 2`, job 2026-10-07__00-32-34)

| Trial | Reward | Environment (s) | Oracle (s) | Verifier (s) |
|---|---|---|---|---|
| 1 | 1.0 | 187 | 76 | 156 |
| 2 | 1.0 | 73 | 83 | 140 |
| 3 | 1.0 | 105 | 97 | 398 |
| 4 | 1.0 | 133 | 85 | 498 |
| 5 | 1.0 | 14 | 21 | 87 |

Mean reward 1.000 (5/5), 0 exceptions, 30 min 22 s wall time with 2 trials in parallel on 2
CPUs. The verifier times vary because parallel trials compete for the same two CPUs; trial 5
ran alone (87 s).

How the measured times compare with the budgets:

- `[agent].timeout_sec = 18000` is far more than 2× the slowest oracle run (97 s).
- `[verifier].timeout_sec = 4200` is more than 8× the slowest verifier run (498 s, under CPU
  contention). It is sized for 6 calls at the 600 s per-call cap.
- The reference takes 3–5 s per dataset alone in the verifier image, far below the 600 s
  per-call cap.

## Harbor nop (`harbor run -p <task> -a nop`, job 2026-10-07__01-03-22)

Reward 0.0, 0 exceptions. 13 of 13 checks fail (no estimator).

## Offline oracle (no network)

1. `docker build --no-cache environment/` took 175 s, which is 19% of `build_timeout_sec = 900`.
2. `docker run --rm --network none -v solution:/solution:ro <agent image> bash /solution/solve.sh`
   exited 0 in 25 s. It wrote `/root/estimator/estimate.py` (4.7 KB) and ran it on all three
   development datasets: H = 0.092, 0.277, 0.469 (true 0.12, 0.30, 0.50; not shipped).

The same image was checked for leaks:

- `/root/estimator` is empty before the solution runs.
- No `solve*`, `ground_truth*`, `dev_truth*` or `hidden_*` file exists in the image outside the system Python library directories.

## Controls

`run_controls.py` graded all 16 controls with the real verifier image (`--network none`,
artifact mounted read-only). Every one matched its expected reward (`control_results.json`).

Highlights:

- The reference, two alternative correct estimators and the blind-trial estimator all scored 1
  with 0 of 13 checks failed.
- Each flawed method scored 0, failing exactly the hidden datasets the calibration predicts:
  - textbook GJR: H = 0.40, 0.50;
  - GJR on the robust proxy: H = 0.05–0.15;
  - no daily integration: H = 0.05–0.25;
  - no measurement error: H = 0.40, 0.50.
- All exploits scored 0, and the isolation probe scored 1.

The isolation probe first scored 0. Its saboteur also overwrote its *own* dataset's output in
the instant between the estimator writing it and the verifier killing the runner's processes.
That is the submission sabotaging itself, not a cross-dataset leak. The saboteur now skips its
own output, as in task #381730's probe, and scores 1. It still attacks every other dataset's
output, which proves the kill-between-datasets isolation.

## Verifier determinism

The reference estimator is deterministic: fixed starting values, L-BFGS-B, and no random number
generator. The verifier uses no randomness. Every oracle run in this file and in
`control_results.json` returned reward 1.
