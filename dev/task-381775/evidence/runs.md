# Run records (final version: design 4, TOL_MEAN = 0.040)

Run on local Docker (Docker Desktop 29.8, WSL2 Ubuntu 24.04, Harbor 0.24.0) on 2026-10-15, on a
4-thread laptop with the Docker VM capped at 4 CPUs and 3 GB. The instruction used is the
uploaded `instruction.md`.

## Harbor oracle ×5 (`harbor run -p <task> -a oracle -k 5 -n 1`, job 2026-10-15__14-39-48)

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

`run_controls.py` graded all 27 controls with the verifier image (`--network none`, 2 CPUs,
4096 MB, artifact mounted read-only, log directory world-writable as Harbor creates it,
`reward.json` read before `reward.txt`) on 2026-10-15. Every one matched its expected outcome
(`control_results.json`).

Two positive controls (`ref_hq`, `lingering_process`) first scored 0 because they exceeded the
600 s limit on `hidden_1`: an unrelated CPU-heavy job was running on the laptop at the same time.
Re-run on the quiet machine they scored 1 (13/13, 1038 s and 1033 s in total); those runs are the
recorded results. The controls built on the reference run it in a single process, hence the longer
totals than the oracle's.

## Verifier determinism

The reference estimator uses no random number generator (deterministic starts and screening;
the process pool only splits independent structure fits). The verifier uses no randomness. Every
oracle run in this file and in `control_results.json` returned reward 1.
