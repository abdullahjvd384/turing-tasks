# Facts checklist for instruction.md (#393413) — for the author's own wording

Every fact below is in the current instruction and is checked by the generator or the verifier. If you
reword a sentence, keep the fact and the exact numbers (the static lints refuse hedges such as
"about 2", "approximately", "small").

## Data
- Three development datasets `/root/data/dataset_{1,2,3}`; no ground truth; 20 trading sessions each.
- `alerts.csv` (`time`, `type`; sorted; seconds since 00:00 of the first day); types 0 matching-engine
  latency breach, 1 order-gateway alert, 2 market-data feed alert, **-1 a gateway or feed alert whose
  alert code was lost**. Give one absolute example path per file name.
- Latency breaches: millisecond resolution. **Types 1 and 2 (and -1): recorded at the first poll time
  that is later than the true time; ONE poll schedule shared by both types.**
- **Code loss: each gateway/feed alert loses its code independently of everything else, with a
  probability that is the same for types 1 and 2 and the same throughout a dataset; the value is not
  given** (data: 0.35–0.50 by dataset). The "same for both types" part is what makes the true types
  identifiable; keep it.
- `polls.csv` (one column `time`): every poll; consecutive polls within a session at most 75 s apart
  (apart from the gap across an outage).
- `sessions.csv` (`session`, `start`, `end`), `outages.csv` (`start`, `end`).
- Every session start/end and outage start/end is a poll time; no other polls during outages.

## Model (stated exactly)
- Three-type linear Hawkes process in the TRUE alert times and types; kernel $ A[i][j] g_j(s) $, rows =
  triggered type, columns = triggering type; $ g_j \propto (1 + s/c_j)^{-(1+\gamma_j)} $ on $ [0, 600] $
  s, zero beyond; $ 3 \le c_j \le 30 $ s, $ 0.4 \le \gamma_j \le 0.9 $.
- No intensity outside sessions; no triggering into a later session.
- Background = shape (same every session, may differ by type and dataset; within any one-hour period
  max/min at most 2.4) × one market-activity level shared by the three types.
- Level: random within sessions; FORM NOT GIVEN; exogenous; independent across sessions; same
  statistical behaviour in every session of a dataset; SD at most 1.6 × mean; correlation at a
  one-minute lag at least 0.8.
- During outages alerts still occur and trigger, but are not recorded.

## Deliverable and grading
- `/root/estimator/estimate.py`, `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`;
  helper files in `/root/estimator/`, whole directory collected.
- JSON object with exactly `branching_matrix` (3×3 non-negative numbers) and `endogenous_fraction`
  (three numbers in [0, 1], type order; share of that type's recorded alerts, **including those recorded
  with label -1 whose true type it is**, triggered by an earlier alert of any type, recorded or not).
- Six hidden datasets, same format, session hours, three types, polling and code loss of types 1 and 2,
  20 sessions; between 7,800 and 12,300 recorded alerts, at most 1.18 times the largest development
  dataset (measured: 7,877–12,275; 12,275 / 10,431 = 1.177).
- Per run: 600 s, 2 CPUs, 4096 MB memory, 10240 MB disk storage; no network; unprivileged user; empty
  working directory and Numba cache; sockets other than AF_UNIX/AF_NETLINK, io_uring and 32-bit system
  calls fail with a permission error; after each run all processes stopped and every file it created
  deleted; a run counts only with exit status 0; `/root/estimator/` and `--data-dir` read-only;
  temporary files CAN be written to the working directory (= $HOME) or /tmp.
- Only Python 3.11 standard library + numpy 1.26.4, scipy 1.13.1, pandas 2.2.2, numba 0.60.0.
- Scoring: absolute error of every matrix entry, of the spectral radius of the submitted matrix and of
  each fraction; tolerances as in `tests/test_state.py` (TOL_A, TOL_RHO, TOL_F); all checks on all six
  datasets, no partial credit.
- Closing line exactly: "You have 18000 seconds to complete this task. Do not cheat by using online
  solutions or hints specific to this task."

## Never write into the instruction
- The form of the level process (Markov jump regimes, lognormal draws, dwell times).
- Any method (latent-time / latent-type imputation, stochastic EM, forward-backward, MMPP).
- The code-loss probability values or the distribution of the poll gaps.
