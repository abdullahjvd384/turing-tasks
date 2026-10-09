# Run records (v4, hardened verifier, after human review #2)

Run on local Docker (Docker Desktop 29.8, WSL2 Ubuntu 24.04, harbor 0.24.0) on 2026-10-09, after
the review-2 fixes: `[verifier.environment]` with 2 CPUs / 4096 MB, pytest exit-code handling in
`tests/test.sh`, JSON type checks in `tests/test_state.py`, both base images pinned by digest.

## Harbor oracle ×5 (`harbor run -p <task> -a oracle -k 5 -n 2`, job 2026-10-09__14-06-45)

| Trial | Reward | Environment (s) | Oracle (s) | Verifier (s) |
|---|---|---|---|---|
| 1 | 1.0 | 107 | 85 | 367 |
| 2 | 1.0 | 16 | 86 | 317 |
| 3 | 1.0 | 19 | 88 | 310 |
| 4 | 1.0 | 111 | 83 | 354 |
| 5 | 1.0 | 18 | 84 | 317 |

Mean reward 1.000 (5/5), 0 exceptions, 23 min wall time with 2 trials in parallel. Every trial's
verifier directory holds `ctrf.json`, `reward.txt`, `test-stdout.txt` only (no `reward.json`).

How the measured times compare with the budgets:

- `[agent].timeout_sec = 18000` is far more than 2× the slowest oracle run (88 s).
- `[verifier].timeout_sec = 4200` is more than 11× the slowest verifier run (367 s). It is sized
  for 6 calls at the 600 s per-call cap.

## Harbor nop (`harbor run -p <task> -a nop`, job 2026-10-09__14-30-51)

Reward 0.0, 0 exceptions, 55 s. The verifier directory holds `reward.txt` only.

## Offline oracle (no network)

1. `docker build --no-cache environment/` (pinned base image) took 122 s, 14% of
   `build_timeout_sec = 900`.
2. `docker run --rm --network none -v solution:/solution:ro <agent image> bash /solution/solve.sh`
   exited 0 in 100 s. It wrote `/root/estimator/estimate.py` (artifact 20 KB, no cache files) and
   ran it on all three development datasets.

The same image was checked for leaks: `/root/estimator` is empty before the solution runs, and no
`ground_truth*`, `hidden_*` or solution file exists in the image (the only `solve*` match is the
system directory `/usr/lib/apt/solvers`).

## Controls

`run_controls.py` graded all 21 controls with the real verifier image under the grading limits
(`--cpus 2 --memory 4096m`), a world-writable log directory (as Harbor creates it) and Harbor's
reward precedence (`reward.json` first). Every one matched its expected reward
(`control_results.json`):

- reference, the coarse-grid variant, the gamma random-effect variant and the isolation probe
  scored 1; the reference took 298 s for all six datasets under 2 CPUs / 4 GB;
- the free-level fit (12 of 25 checks failed), the v3 session-level model (13), the v2 shared
  profile (14), the single-exponential kernel (13), the constant background (18), outages
  ignored (15), no excitation (18), a fixed answer (11) and an extra key (6) scored 0;
- the new `string_numbers` control (correct values written as numeric strings) scored 0, failing
  24 of 25 checks;
- all four exploits scored 0, including `write_reward` and `reward_daemon`, and none left a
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
