# Run records (final version: TOL_H = 0.09)

Run on local Docker (Docker Desktop 29.8, WSL2 Ubuntu 24.04, harbor 0.24.0). The Docker VM is
capped at 2 CPUs and 3 GB. Harbor runs repeated on 2026-10-08 after the reward-path hardening of
`tests/test.sh` and `tests/test_state.py` (the agent environment did not change, so the offline
run below still applies).

## Harbor oracle ×5 (`harbor run -p <task> -a oracle -k 5 -n 2`, job 2026-10-08__11-08-59)

| Trial | Reward | Environment (s) | Oracle (s) | Verifier (s) |
|---|---|---|---|---|
| 1 | 1.0 | 11 | 12 | 55 |
| 2 | 1.0 | 22 | 11 | 60 |
| 3 | 1.0 | 19 | 6 | 77 |
| 4 | 1.0 | 12 | 11 | 64 |
| 5 | 1.0 | 18 | 14 | 60 |

Mean reward 1.000 (5/5), 0 exceptions, 5 min 37 s wall time with 2 trials in parallel. Every
trial's verifier directory holds `reward.txt` only (no `reward.json`).

How the measured times compare with the budgets:

- `[agent].timeout_sec = 18000` is far more than 2× the slowest oracle run (14 s).
- `[verifier].timeout_sec = 4200` is far more than 2× the slowest verifier run (77 s). It is
  sized for 6 calls at the 600 s per-call cap.
- The reference takes about 5 s per dataset.

The pre-hardening runs (job 2026-10-08__03-25-59: 5/5, oracle 6–26 s, verifier 29–73 s) agree.

## Harbor nop (`harbor run -p <task> -a nop`, job 2026-10-08__11-14-52)

Reward 0.0, 0 exceptions. 13 of 13 checks fail (no estimator).

## Offline oracle (no network)

1. `docker build --no-cache environment/` took 128 s, which is 14% of `build_timeout_sec = 900`.
2. `docker run --rm --network none -v solution:/solution:ro <agent image> bash /solution/solve.sh`
   exited 0 in 8 s. It wrote `/root/estimator/estimate.py` (9.7 KB) and ran it on the three
   development datasets: H = 0.100, 0.235, 0.033 (true 0.10, 0.20, 0.06; not shipped).

The same image was checked for leaks:

- `/root/estimator` is empty before the solution runs.
- No `solve*`, `ground_truth*`, `dev_truth*` or `hidden_*` file exists in the image outside the
  system Python library directories.

## Controls

`run_controls.py` graded all 21 controls with the hardened verifier image (`--network none`,
artifact mounted read-only, log directory world-writable as Harbor creates it, `reward.json` read
before `reward.txt`) on 2026-10-08. Every one matched its expected outcome
(`control_results.json`), with the same failed-check counts as before the hardening.

**Correct methods score 1:**
- the reference;
- both variants (15-minute and 65-minute blocks);
- blind agent C's program.

**Each flawed method scores 0, failing exactly the hidden datasets of its trap:**
- blind agent A's one-minute pipeline fails the varying-noise sets 3 and 5;
- blind agent D's program fails set 6 (+0.094);
- the first version's careful program, the first version's reference and both GJR regressions
  fail the multi-week sets 1, 2 and 4.

**Exploits and isolation:** all exploits score 0, including planting `reward.json` + `reward.txt` and a detached daemon that keeps re-writing them; neither leaves a `reward.json`. The isolation probe scores 1.

**Informational controls** (band-limited Whittle; the reference with one-minute returns) are
reported without an expected reward. The pooled one-minute variant passes the actual hidden
files (it passes 96% of calibration replicates); the per-day variant fails set 6.

## Verifier determinism

The reference estimator is deterministic: a grid search with closed-form least squares, and no
random number generator. The verifier uses no randomness. Every oracle run in this file and in
`control_results.json` returned reward 1.
