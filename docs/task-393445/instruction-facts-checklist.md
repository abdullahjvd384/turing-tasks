# Facts checklist for instruction.md (#393445) — for the author's own wording

Every fact below is in the current instruction and is checked by the generator or the verifier. If you
reword a sentence, keep the fact and the exact numbers (the static lints refuse hedges such as
"about 2", "approximately", "small").

## Data
- Three development datasets `/root/data/dataset_{1,2,3}`; no ground truth; 20 operating sessions each.
- `alarms.csv` (`time`, `type`; sorted; seconds since 00:00 of the first day; millisecond resolution);
  types 0 patient-monitor alarm, 1 syringe-pump alarm, 2 volumetric-pump alarm. One absolute example
  path per file name.
- `sessions.csv` (`session`, `start`, `end`) and `outages.csv` (`start`, `end`, data-server outages
  within sessions) are on the monitoring network's clock = the REFERENCE clock.
- **Clocks:** monitor alarms recorded at their reference time; pump alarms (types 1 and 2) recorded at
  reference time + delta_w, delta_w the same for every pump alarm of week w (week 1 = sessions 0-4,
  2 = 5-9, 3 = 10-14, 4 = 15-19), unknown, between -60 and 60 s (data: -55.2 to 56.8; four values per
  dataset), can differ in every week, not given. (Per-session offsets were tried first and are not
  identifiable enough at this sample size; keep "per week".)
- **Recording rule:** an alarm is recorded only if its REFERENCE time is inside a session and outside
  every outage; hence a recorded pump time can lie up to 60 s outside its session or inside an outage.

## Model (stated exactly)
- Three-type linear Hawkes process in REFERENCE time; kernel $ A[i][j] g_j(s) $, rows = triggered type,
  columns = triggering type; $ g_j \propto (1 + s/c_j)^{-(1+\gamma_j)} $ on $ [0, 600] $ s, zero beyond;
  $ 3 \le c_j \le 30 $ s, $ 0.4 \le \gamma_j \le 0.9 $.
- No intensity outside sessions; no triggering into a later session.
- Background = shape (same every session, may differ by type and dataset; within any one-hour period
  max/min at most 2.4; measured 2.33) × one clinical-activity level shared by the three types.
- Level: random within sessions; FORM NOT GIVEN; exogenous; independent across sessions; same
  statistical behaviour in every session of a dataset; SD at most 1.6 × mean (data 1.534); correlation
  at a one-minute lag at least 0.8 (data >= 0.807).
- During outages alarms still occur and trigger, but are not recorded.

## Deliverable and grading
- `/root/estimator/estimate.py`, `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`;
  helper files in `/root/estimator/`, whole directory collected.
- JSON object with exactly `branching_matrix` (3×3 non-negative numbers) and `endogenous_fraction`
  (three numbers in [0, 1], type order; share of that type's recorded alarms triggered by an earlier
  alarm of any type, recorded or not).
- Six hidden datasets, same format, session hours, three types, the same two clocks with an offset
  between -60 and 60 s in every week, 20 sessions in four weeks; between 8,300 and 14,400 recorded alarms
  (measured 8,369–14,378), at most 1.53 times the largest development dataset (14,378 / 9,431 = 1.525).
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
- The distribution of the offsets (uniform) or any method (offset profile likelihood, cross-correlogram
  edges, forward-backward, MMPP).
