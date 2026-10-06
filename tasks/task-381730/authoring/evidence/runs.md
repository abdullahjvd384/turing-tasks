# Run records

**Final verifier (2026-10-06, after auto-review fixes):** Harbor oracle ×5 scored 5/5 (mean 1.000, 0 exceptions) and Harbor nop scored 0. All 14 controls in `control_results.json` match their expected reward. The tables below are from the first full run on 2026-10-05.

Run on local Docker (Docker Desktop 29.5.3, WSL2 Ubuntu 24.04, harbor 0.24.0) on 2026-10-05.

## Harbor oracle ×5 (`harbor run -p <task> -a oracle -k 5 -n 2`, job 2026-10-05__23-04-01)

| Trial | Reward | Env setup (s) | Agent / oracle (s) | Verifier (s) | Total (s) |
|---|---|---|---|---|---|
| 1 | 1.0 | 14 | 31 | 146 | 208 |
| 2 | 1.0 | 19 | 38 | 141 | 212 |
| 3 | 1.0 | 15 | 26 | 107 | 156 |
| 4 | 1.0 | 22 | 38 | 129 | 205 |
| 5 | 1.0 | 15 | 32 | 143 | 200 |

Mean reward 1.000 (5/5), 0 exceptions.

How the measured times compare with the budgets:

- `[agent].timeout_sec = 18000` is far more than 2× the slowest oracle run (38 s).
- `[verifier].timeout_sec = 4200` is more than 2× the slowest verifier run (146 s). It is sized
  for 6 calls at the 600 s per-call cap.

## Harbor nop (`harbor run -p <task> -a nop`, job 2026-10-05__22-57-06)

Reward 0.0. 25 of 25 checks fail: the estimator is missing, and there is no output on any
dataset.

## Offline oracle (no network)

1. `docker build --no-cache environment/` took 179 s, which is 20% of `build_timeout_sec = 900`.
2. `docker run --rm --network none -v solution:/solution:ro <agent image> bash /solution/solve.sh`
   exited 0 in 27 s. It wrote `/root/estimator/estimate.py` (artifact size 12 KB) and ran it on
   all three development datasets.

The same image was checked for leaks:

- `/root/estimator` is empty before the solution runs.
- No `solve*` or `ground_truth*` file exists anywhere in the image.
- `/root/data` contains only `dataset_1..3`.

## Verifier determinism

The reference estimator is deterministic: fixed starting points, L-BFGS-B, and no random number
generator. The verifier uses no randomness. The five Harbor oracle trials all returned reward 1,
and so did every standalone verifier run (`control_results.json`).

## Not yet done (requires a model API key)

- Frontier-agent trial: `harbor run -p <task> -a claude-code -m <provider/model>`, followed by a
  transcript review (`harbor analyze`).
