# Facts checklist for instruction.md (#392869) — for the author's own wording

Every fact below is in the current instruction and is checked by the generator or the verifier. If you
reword a sentence, keep the fact and the exact numbers (the static lints refuse hedges such as
"about 2", "approximately", "small").

## Data
- Three development datasets `/root/data/dataset_{1,2,3}`; no ground truth.
- `engagement.csv` (`time`, `type`; sorted; seconds since 00:00 of the first day); types 0 chat
  message, 1 reaction, 2 tip. Give one absolute example path per file name.
- Chat messages and reactions: millisecond resolution. **Tips: recorded at $ 60 \lfloor t / 60 \rfloor $
  (rounded down to the whole minute).**
- `broadcasts.csv` (`broadcast`, `start`, `end`), `outages.csv` (`start`, `end`); broadcasts and outages
  start and end on whole minutes.

## Model (stated exactly)
- Three-type linear Hawkes process in the TRUE event times; kernel $ A[i][j] g_j(s) $, rows = triggered
  type, columns = triggering type; $ g_j \propto (1 + s/c_j)^{-(1+\gamma_j)} $ on $ [0, 600] $ s, zero
  beyond; $ 3 \le c_j \le 30 $ s, $ 0.4 \le \gamma_j \le 0.9 $.
- No intensity outside broadcasts; no triggering into a later broadcast.
- Background = shape (same every broadcast, may differ by type and dataset; within any one-hour period
  max/min at most 2.4) × one audience level shared by the three types.
- Level: random within broadcasts; FORM NOT GIVEN; exogenous (not influenced by the events); independent
  across broadcasts; same statistical behaviour in every broadcast of a dataset; SD at most 1.6 × mean;
  correlation at a one-minute lag at least 0.8.
- During outages events still occur and trigger, but are not recorded.

## Deliverable and grading
- `/root/estimator/estimate.py`, `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`;
  helper files in `/root/estimator/`, whole directory collected.
- JSON object with exactly `branching_matrix` (3×3 non-negative numbers) and `endogenous_fraction`
  (three numbers in [0, 1], type order; share of that type's recorded events triggered by an earlier
  event of any type, recorded or not).
- Six hidden datasets, same format, broadcast hours, three types, tip-time recording, 20 broadcasts;
  8,500-15,500 recorded events, at most 1.35 × the largest development dataset.
- Per run: 600 s, 2 CPUs, 4096 MB memory, 10240 MB disk storage; no network; unprivileged user; empty
  working directory and Numba cache; sockets other than AF_UNIX/AF_NETLINK, io_uring and 32-bit system
  calls fail with a permission error; after each run all processes stopped and every file it created
  (working directory, /tmp, anywhere) deleted; a run counts only with exit status 0; `/root/estimator/`
  and `--data-dir` read-only; temporary files CAN be written to the working directory (= $HOME) or /tmp.
- Only Python 3.11 standard library + numpy 1.26.4, scipy 1.13.1, pandas 2.2.2, numba 0.60.0.
- Scoring: absolute error of every matrix entry, of the spectral radius of the submitted matrix and of
  each fraction; tolerances as in `tests/test_state.py` (TOL_A, TOL_RHO, TOL_F); all checks on all six
  datasets, no partial credit.
- Closing line exactly: "You have 18000 seconds to complete this task. Do not cheat by using online
  solutions or hints specific to this task."

## Never write into the instruction
- The form of the level process (Markov jump regimes, lognormal draws, dwell times).
- Any method (latent-time imputation, stochastic EM, forward-backward, MMPP).
