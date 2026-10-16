# instruction.md — facts checklist (#390027, hawkes-shared-activity-branching)

**The instruction is the author's text.** #390027 is a close variant of #381730, so
`tasks/task-390027/instruction.md` is the author's #381730 v5 instruction with the *minimal
factual* corrections listed in §F (made by Claude; disclose them on the submission form, or
rewrite those sentences in your own words). This file lists every fact the instruction must
contain; it is not a draft.

## A. The data (inputs) — unchanged from #381730

- Three development datasets at `/root/data/dataset_1`, `/root/data/dataset_2`, `/root/data/dataset_3`;
  order-flow events of three related instruments over 20 trading sessions; no ground truth.
- `events.csv` (`time`, `instrument`; seconds since 00:00 of the first day, millisecond resolution,
  sorted; labels 0, 1, 2), `sessions.csv` (`session`, `open`, `close`), `outages.csv` (`start`, `end`).
  One absolute example path per basename (Check 5), not a list of every file.

## B. The model

- Three-type linear Hawkes process; kernel `A[i][j] g_j(s)`; `g_j` the truncated power law
  $ (1 + s / c_j)^{-(1 + \gamma_j)} $ on $ 0 \le s \le 600 $, zero beyond; rows triggered, columns
  triggering. Zero intensity outside sessions; nothing triggered across the overnight gap.
- Background = time-of-day shape × activity level. Shape: the same in every session, may differ
  between instruments and datasets; no features shorter than about an hour, but up to about a
  factor of 2 within the first or last hour (measured on the nine #390027 datasets: see §G).
- **NEW in #390027: the activity level is ONE level shared by all three instruments** (the same
  level multiplies every instrument's shape). It changes randomly within every session, its form
  is not given, it is independent of the events and of other sessions, and its statistical
  behaviour is the same in every session of a dataset.
  - This fact must be stated: an estimator with an independent level per instrument fails the
    hidden sets (the `indep_hmm` / `indep_ar1` controls), so it is a verdict-changing convention
    (reviewer dimension A4).
  - **Do NOT** mention regimes, jumps, switching, Markov, Poisson, persistence, lognormal, how
    large or how long the swings are, or any method.
- Outages: the process keeps running (events occur and can trigger later events) but nothing is recorded.

## C. Deliverable and execution contract

- `/root/estimator/estimate.py` (helpers allowed in `/root/estimator/`, whole directory collected);
  `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`.
- JSON object with exactly `branching_matrix` (3×3 non-negative numbers, the estimate of $ A[i][j] $)
  and `endogenous_fraction` (three numbers in [0, 1], label order; share of recorded events
  triggered by an earlier event of any instrument, recorded or not).
- Six hidden datasets, same family, same format and session times, three instruments, 20 sessions.
- **Per run: 600-second wall-clock limit, 2 CPUs and 4096 MB of memory** (the exact
  `[verifier.environment]` numbers, in the sentence that gives the time limit), no network,
  unprivileged user, empty working directory and Numba cache, nothing kept between runs.
- **NEW (rule of 2026-10-15): "A run counts only if the program exits with status 0."**
- Hidden datasets hold **between about 17,000 and 32,000 recorded events**, up to about 1.5 times
  the largest development dataset (facts: hidden 17,894–31,583; dev 19,162–22,058; ratio 1.43).
- Only the standard library + `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, `numba==0.60.0`.
- `/root/estimator/` and `--data-dir` are read-only during grading; temp files go to the working
  directory (= `$HOME`) or `/tmp`.

## D. Scoring

- Every `branching_matrix` entry, the spectral radius of the submitted matrix, and every
  `endogenous_fraction` against the realised share, absolute errors; tolerances **0.10 / 0.07 /
  0.10** (= `TOL_A`, `TOL_RHO`, `TOL_F` in `tests/test_state.py`). Pass only if every check passes
  on every hidden dataset; no partial credit.

## E. Closing line (exact, last paragraph)

`You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.`

## F. Edits made to the #381730 text (disclose)

See `docs/task-390027/PROJECT_LOG.md` §4 for the exact before/after of every changed sentence.

## G. Measured facts

See `docs/task-390027/PROJECT_LOG.md` §5.
