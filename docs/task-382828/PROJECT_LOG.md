# Project log — slot #382828: tail shape of rainfall depths under a hidden persistent intensity scale

Statistics slot. Id 382828 previously held a different task (Tully–Fisher calibration), dropped
and removed in commit 2eb60e1. This is a new task on the same id: nothing from the old task is
restored or reused.

**This file names the hidden forms and the estimators that fail. It and `dev/task-382828/` must not
be readable by any blind-trial agent** (run trials in a sandbox outside the repository, as for
#382876).

**State on 2026-10-13 (end of the first session, office PC): prototype only. The design is NOT
settled, no data are generated, no reference solution, no calibration, no controls, no blind
trial, no `instruction.md`, no `task.toml`, no README.** Read §4 (what the prototypes showed) and
§6 (next steps) before doing anything else.

## 0. The idea (author, 2026-10-13)

Candidate 2 of the author's idea research ("Statistics task ideas agents fail", extremes note,
candidate A). On the office PC the report and the notes are in `reports/` and `research_notes/`,
which are **untracked**; the essentials are repeated here.

- Data per dataset: one file of consecutive wet-interval rainfall depths at a gauge
  (20,000–40,000 wet hours in the note).
- Stated model: $ x_t = s_t W_t $, the $ W_t $ independent generalized Pareto with survival
  function $ (1 + \xi w)^{-1/\xi} $, independent of the positive scale $ s_t $; the scale varies
  with storm type, season and year in a form that is not given. Output: $ \xi $.
- Claimed crux: a scale mixture of GPDs is almost exactly a GPD with a larger shape, so the
  default peaks-over-threshold fit is self-consistent and wrong by +0.08 to +0.10; higher
  thresholds, local standardisation and a one-timescale latent model each fail differently.
- Flags the note itself raised: the scale-invariant likelihood of short blocks is a partial exact
  identity; a generic two-component latent-scale filter "may be what a max-effort agent writes
  first"; the reference was slow and run on 2–4 replicates only.

The author's hardening rules apply (`docs/HARDENING_PRINCIPLES.md`): a trap inside a fully stated
model does not work; difficulty survives only when the agent's own checks cannot see the error;
combine a long-diagnostic crux with a default-attractor crux; state the metric and the threshold
and hide only the form of the structure.

## 1. What exists in the repository

| Path | Content | Status |
|---|---|---|
| `tasks/task-382828/environment/Dockerfile`, `requirements.txt` | copied from #382876 (digest-pinned image, numpy/scipy/pandas/numba) | still says "line lists" in a comment; data folder empty |
| `tasks/task-382828/tests/Dockerfile`, `requirements.txt`, `test.sh` | copied from #382876 (reward path locked, exit-code rule) | comments still say "line lists" |
| `tasks/task-382828/tests/test_state.py` | adapted: one key `xi`, complete contract before the accuracy check, `hidden_depths.csv` → `depths.csv`, `TOL_XI = 0.03` | **placeholder tolerance**, file layout provisional |
| `dev/task-382828/prototype/` | every prototype script and result log of §3–§4 | scratch quality, not shipped |
| `docs/task-382828/PROJECT_LOG.md` | this file | |

Missing: `instruction.md`, `task.toml`, `README.md`, `solution/`, data, generator, controls,
calibration, facts checklist, upload zip. `tools/make_upload.py 382828` will refuse.

Provisional interface (not final): development data `/root/data/gauge_k/depths.csv`; program
`/root/estimator/estimate.py --data-dir <DIR> --output <FILE>`; output `{"xi": <number>}`.

## 2. A fact the instruction must state (found on 2026-10-13)

**The shape is not identifiable unless the scale has no part that changes independently from one
interval to the next.** With $ E $ a unit exponential and $ \Lambda \sim \mathrm{Gamma}(1/\xi) $
(rate $ 1/\xi $), $ W = E / \Lambda $ is GPD($ \xi $). For any $ \xi' < \xi $,
$ \mathrm{Gamma}(1/\xi) \overset{d}{=} \mathrm{Gamma}(1/\xi') \times \mathrm{Beta}(1/\xi, 1/\xi' - 1/\xi) $,
so GPD($ \xi $) is exactly GPD($ \xi' $) times an independent scale factor. A model with shape
$ \xi' $ and an extra i.i.d. scale factor fits the data exactly as well. Consequences:

- The instruction has to state a persistence fact (for example that the scale is constant over
  runs of consecutive wet intervals, with a number for how often it may change). This is a
  verdict-changing convention (review dimension A4), not a hint.
- In every flexible latent-scale model the likelihood has a nearly flat ridge: lower $ \xi $ with
  more fast mixing. Models that are too rigid drift up, models that are too flexible drift down.
- **EM stops early on that ridge.** A standard EM (and a SQUAREM-accelerated one) stopped at
  $ \hat\xi = 0.110 $ and 0.109 where the true maximum was at 0.094 and 0.078 (log-likelihood
  differences of 0.6 and 2.8; runs at $ n = 20{,}000 $). Direct maximisation with the exact gradient (Fisher's identity from
  the E-step, L-BFGS-B) is required. This is a real numerical hazard for any agent that writes
  Baum–Welch.

## 3. Prototype code (`dev/task-382828/prototype/`)

Run from that folder with the repo's `.venv` (Python 3.11, numpy 1.26.4, scipy 1.13.1,
numba 0.60.0) and `PYTHONDONTWRITEBYTECODE=1`. Keep long outputs in `.calib_tmp/` (another Claude
process wipes the temp folder).

| File | What it is |
|---|---|
| `gen.py` | index-time generator: log-scale = sum of independent Markov-jump components (dwell in observations; normal, two-point, exponential, uniform laws) |
| `gen2.py` | clock-time generator: wet spells and dry gaps, components are jump processes in clock hours |
| `engine2.py`, `est4.py` | lattice latent-scale model with up to 3 jump components (normal, free or fixed-uniform laws), exact gradient, L-BFGS-B |
| `pj.py` | **candidate reference**: sum of independent K-point (binary by default) jump components with free values, probabilities and redraw rates; exact likelihood and gradient (checked against finite differences to 1e-6); forward selection of the number of components by BIC |
| `pjc.py` | the same in clock time (redraw probability over a gap of $ g $ hours is $ 1 - (1-r)^g $) |
| `est_k.py` | classical K-state hidden Markov model with GPD emissions, free transition matrix, K by BIC |
| `est.py`, `est_blocks.py` | POT, scale-invariant likelihood of pairs, of wet spells and of within-spell pairs |
| `p2.py`, `p3.py`, `t7.py` | the experiments of §4; `show2.py`, `show3.py` tabulate their logs |
| `logs/` | raw output of every run quoted below |

## 4. What the prototypes showed

All runs: true $ \xi = 0.10 $, $ n = 40{,}000 $ unless stated, **2–4 replicates per form** (the
office PC was shared with another session's calibration and trials, so runs were slow). Treat the
second decimal as indicative. `a2` is a fixed two-component model with free 5-point laws, i.e.
what a careful agent would plausibly write; `ref` is `pj.greedy` (binary components, BIC).

### 4.1 Single component and two timescales (`p2.py`, lattice model, exact MLE)

| Form (dwell in observations, SD of log-scale) | pairs | 1 comp. normal | 1 comp. free | 2 comp. normal | 2 comp. free | K-state BIC |
|---|---|---|---|---|---|---|
| jump dwell 3, normal 0.5 (3 reps) | 0.165–0.174 | 0.121, 0.065, 0.095 | 0.119, 0.063, 0.094 | 0.117, 0.060, 0.100 | 0.111, 0.057, 0.095 | 0.107, 0.072, 0.099 |
| jump dwell 3, two-point 0.5 (3 reps) | 0.183–0.208 | 0.126–0.133 | 0.106–0.121 | 0.122–0.130 | 0.115–0.123 | 0.114–0.127 |
| jump dwell 6, normal 0.5 (3 reps) | 0.115–0.159 | 0.095, 0.103, 0.100 | 0.095, 0.104, 0.101 | 0.091, 0.098, 0.098 | 0.092, 0.101, 0.095 | 0.099, 0.105, 0.105 |
| jump dwell 6, two-point 0.5 (3 reps) | 0.116–0.141 | 0.099, 0.097, 0.090 | 0.102, 0.089, 0.082 | 0.116, 0.091, 0.105 | 0.094, 0.090, 0.082 | 0.102, 0.091, 0.082 |

Earlier EM runs at $ n = 20{,}000 $ (unconverged, indicative only): on fast dwell 3 + slow
dwell 300 a one-component model gave 0.196–0.204 (+0.10), POT at the 90% quantile +0.07 to +0.16.

Readings:
- **Dwell 3 is too fast to be useful.** Even the true parametric model is off by −0.035 to
  +0.027 at $ n = 40{,}000 $. Fast-switching hidden sets, which the note relied on to exclude the
  pair likelihood, cannot carry a tight tolerance.
- At dwell 6 the true model is good to about ±0.005 (normal law) or ±0.01–0.02 (two-point law).
- **The law of the scale values hardly matters once the cells are long enough to be precise**: a
  lognormal assumption on two-point data at dwell 6 gave 0.099, 0.097, 0.090 although its
  log-likelihood was 134–164 lower. The "non-lognormal law" lever is weak exactly where the
  reference is precise.

### 4.2 Multi-level cascades (`p3.py`, index time)

Forms: `cA` five two-point levels (dwell 6, 24, 96, 384, 1536; SD 0.25 each); `cB` six normal
levels (5 … 1215, SD 0.22); `cD` three normal levels (8, 60, 600; SD 0.35); `cE` two-point fast
(dwell 6, SD 0.45) + normal 60 + normal 600; `cF` four normal levels (8, 30, 120, 500; SD 0.3);
`cI` five normal levels with four inside the fast band (4, 10, 25, 60, 500; SD 0.3); `cJ` four
two-point levels (5, 12, 30, 75; SD 0.3) + normal 600; `flat` constant scale.

| Form | ref (C chosen) | a2 (two comp.) | a1 (one comp., 7-point law) | K-state BIC | pairs |
|---|---|---|---|---|---|
| cA | 0.103 (4), 0.105 (3) | 0.114, 0.106 | 0.139, 0.133 | 0.134, 0.127 | 0.123, 0.115 |
| cB | 0.104 (4), 0.109 (4) | 0.111, 0.114 | 0.131, 0.136 | 0.127, 0.134 | 0.094, 0.122 |
| cD | 0.095 (4), 0.111 (4) | 0.105, 0.113 | 0.121, 0.137 | 0.121, 0.123 | 0.109, 0.157 |
| cE (1 rep) | 0.100 (4) | 0.103 | 0.148 | 0.122 | 0.128 |
| cF (1 rep) | 0.099 (4) | 0.106 | 0.124 | 0.122 | 0.076 |
| cI | 0.105 (5), 0.103 (4) | 0.108, 0.115 | — | — | 0.101, 0.118 |
| cJ | 0.114 (4), 0.111 (4) | 0.117, 0.117 | — | — | 0.128, 0.135 |
| flat | 0.102, 0.102 (0) | 0.097, 0.098 | 0.097, 0.101 | 0.102, 0.102 | 0.097, 0.107 |
| jump dwell 6, normal 0.5 | 0.090 (3), 0.105 (2) | 0.091, 0.102 | 0.094, 0.104 | 0.099, 0.105 | 0.138, 0.159 |

A fixed-uniform redraw law (`h1u`, an attempt at a structure-free change-point model) gave 0.230
on `cE`: not an escape.

Readings:
- Defaults fail as the note says: POT +0.10 and more, one latent component +0.02 to +0.05,
  K-state regime model with BIC +0.02 to +0.035.
- **A two-component flexible latent-scale model is within +0.003 to +0.017 of the truth on every
  cascade tried; the reference is within −0.005 to +0.014** (and −0.010 on one single-component
  replicate). The two-component model is on average about 0.005 above the reference, which is
  inside the noise of 2 replicates. Depth of the cascade does not break it: the slow levels are pinned by
  the data whatever the model says about their dynamics, and one flexible fast component absorbs
  several fast levels.
- The pair likelihood is noisy (−0.024 to +0.059) and not reliably biased.
- The binary sieve's estimate falls monotonically as components are added and the BIC stopping
  point decides the answer (for example 0.103 at C = 4, 0.090 at C = 5 on `cA`): about ±0.005 of
  wobble on top of the sampling error.
- Reference runtime in the prototype: 40–1,090 s per dataset on the shared machine (four starting
  values per stage, all converging to the same optimum; easy to cut by 3–4×).

### 4.3 Clock-time scale with wet spells and dry gaps (`t7.py`, one dataset)

Levels with clock dwell 8 h, 48 h, 400 h, 4,000 h (normal, SD 0.35, 0.35, 0.3, 0.3); wet spells of
mean 5 h; 40,000 wet hours over 35 years.

| Estimator | $ \hat\xi $ |
|---|---|
| reference with gap-dependent redraw (`pjc.greedy`, C = 5; C = 6 gives 0.107) | 0.110 |
| the same ignoring the gaps (index time, C = 4) | 0.108 |
| two-component model ignoring the gaps | 0.115 |
| scale-invariant likelihood, blocks = wet spells | 0.140 |
| scale-invariant likelihood, pairs within spells | 0.121 |
| scale-invariant likelihood, all consecutive pairs | 0.139 |
| POT above the 90% quantile | 0.228 |

Reading: **the clock-time layer does not separate either.** A model that ignores the gaps is as
accurate as one that uses them. The wet-spell block likelihood fails (+0.04), which is a useful
default attractor, but the latent-scale models do not need the clock.

## 5. Where this leaves the design

1. As the idea stands (hide the form, the number of timescales and the law of the scale), the
   task has strong default attractors but **no demonstrated wall against a careful agent**: a
   two-component flexible latent-scale model, maximised properly, is as accurate as any reference
   I could build. That is the note's own flag (ii), now measured.
2. What does make careful implementations slip, measured or observed here: EM stopping on the
   ridge (§2), local optima when a second component is started badly (a two-component fit ended
   with a lower likelihood than the one-component fit), structure selection wobble, and runtime
   at the hidden sizes. These are hazards, not a wall.
3. Reference accuracy is about ±0.010 at $ n = 40{,}000 $, so a fair tolerance would be
   0.015–0.025 there; the two-component model's error (+0.003 to +0.017) sits inside it. A larger
   $ n $ tightens the tolerance while model bias stays, at the cost of runtime and of my own
   calibration time.
4. This is the same profile as #381730 v5 (a careful local trial passed, both platform models
   failed and the task was approved), but it does not meet the repository rule that a careful
   blind trial must fail.

Levers **not yet tested** (ideas only, no numbers):
- a factor that depends on the hour's position in its wet spell (the #382876 pattern); it is
  visible in position means, so it should stop only agents that do not look;
- a fast regime chain with general transitions (cyclic or anti-persistent), which redraw-type
  components and pair methods cannot represent, times slow levels, which a K-state model cannot;
- a stated recording model (tipping-bucket quantisation with carry-over), which is hard to filter
  exactly but is a fully stated model;
- much larger records ($ n \ge 100{,}000 $, e.g. 10-minute intervals) to make a +0.01 bias fatal.

## 6. Next steps

1. Decide with the author: continue hardening this idea (pick and prototype one of the untested
   levers), or build the current design and let blind trials decide.
2. Whichever is chosen, run a quick blind trial early (low effort, sandbox outside the repo): it
   shows what the default behaviour really is, which so far is only my guess.
3. Then the usual build: generator (shipped as `tests/generate_data.py`, byte-exact), reference
   `solution/estimate.py` from `pj.py` / `pjc.py`, controls including every crux-free method of
   §4, calibration (tolerance rule arithmetically exact), verifier image controls, Harbor oracle
   ×5 and nop, blind trials (low and careful), README, `solution/evidence/`, facts checklist for
   the author's `instruction.md`, `task.toml` (no personal information, both resource sections
   equal), `docs/REVIEW_CHECKS.md` item by item.
4. Root `README.md` has no row for this task yet (it carried another session's uncommitted edit
   on 2026-10-13, so it was left alone).
