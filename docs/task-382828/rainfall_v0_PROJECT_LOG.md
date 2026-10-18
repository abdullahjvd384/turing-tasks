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

## 7. Session 2 (2026-10-14, office PC, Fable 5.1 xhigh): the storm-type coupling lever

Rule applied (author, 2026-10-14): hardening work on Fable 5.1 at extra-high effort; blind trials
stay on Opus 5.5 (quick = low, careful = high) — ask before each launch.

### 7.1 Idea

The independent-component model is beaten only by a structure it cannot represent. Physically
standard in rainfall: **convective storms are intense, with fast and wide hour-to-hour variation;
stratiform rain is calmer, slower and steadier.** So the fast factor's law and dwell depend on the
storm type, which is itself a slow regime. A product of *independent* factors has one fast law
and one fast dwell for all storms; its simulator confirms its estimator; nothing in a residual
plot shows the coupling unless the residual tail is split by regime (long diagnostic). The slow
seasonal/annual factors stay in the design: they are what defeats the general K-state HMM.

Generators: `gen3.py` (geometric runs), `gen4.py` (every run of every factor lasts at least m
intervals, type changes do not cut fast runs). Engine `pjg.py`: product of axes with dense
transition matrices (components `Redraw`, `Coupled` [type × fast on type-specific values],
`AR`, `SMRedraw`, and in `pjg2.py` `SMCoupled2` [type × fast on a shared fast grid, fast runs
≥ m, phase-expanded]); exact gradient (Fisher identity for ξ, μ and values; central differences
of the K²-term function Σ N log T for the transition parameters); gradient-checked to 1e-6.
`search.py`: forward selection by BIC with coupled-block candidates; agent proxies `agent_a2`
(Redraw(5) × Redraw(5)), `agent_a3`, `agent_a2ar` (AR(7) × AR(7)).

### 7.2 Geometric runs, n = 40,000, true ξ = 0.10 (`p4.py`, `p5.py`, `p6.py`; logs in `prototype/logs/`)

Forms (fast factor coupled to a 2-type regime, type dwell 120–150; slow factors dwell 400 and
3,000, SD 0.3 each): `cpl1` levels ±0.4, fast (dwell 4, SD 0.6) vs (20, 0.15), types 50/50;
`cpl4` levels +0.7/−0.3, fast (4, 0.7) vs (25, 0.15), types 30/70; `base` one independent fast
factor (8, 0.4).

| Form, rep | oracle (true structure, 5 fast points, started at the truth) | indep. binary sieve (BIC) | a2 (2 indep. free 5-pt) | a3 | K-state BIC | coupled search |
|---|---|---|---|---|---|---|
| cpl1 0 | 0.119 | 0.132 (C=6) | 0.136 | 0.131 | 0.140 | 0.118 |
| cpl1 1 | 0.100 | 0.108 (C=6) | 0.118 | 0.107 | 0.142 | — |
| cpl1 2 | 0.098 | — | — | — | — | — |
| cpl4 0 | 0.089 | 0.090 (C=5) | 0.103 | 0.096 | 0.108 | — |
| cpl4 1 | 0.099 | 0.088 (C=6) | 0.122 | 0.087 | 0.130 | — |
| cpl4 2 | 0.093 | — | — | — | — | — |
| base 0–2 | 0.095, 0.091, 0.101 | 0.093, 0.090, 0.101 | 0.096, 0.090, 0.101 | 0.093, 0.090, 0.100 | 0.124, 0.111, 0.124 | — |

Readings:
- **The coupling biases the fixed two-component model by +0.014 to +0.023 above the oracle on
  the same data** (cpl1: +0.017, +0.018; cpl4: +0.014, +0.023), and the K-state model by +0.02 to
  +0.04. On uncoupled data all independent models equal the oracle.
- **A flexible independent sieve (5–6 binary factors) escapes partly**: +0.013/+0.008 above the
  oracle on cpl1, ±0.01 on cpl4 (it mimics the type-dependent width with several fast binaries
  of different amplitudes and goes down the ξ–mixing ridge).
- **The noise floor is the problem**: the oracle itself is at 0.119 on cpl1 rep 0 (+0.019) and
  0.089 on cpl4 rep 0, SD about 0.01 with outliers 0.02, because fast and wide variation (dwell 4,
  SD 0.6) is hard to separate from the tail. At a tolerance near 0.02 a model biased by +0.017
  still passes a set about 60 % of the time.
- Dropped as too slow/noisy for the decision: geometric forms `cpl2` (SD-only coupling), `cpl3`
  (dwell-only), `cpl5` (no level offset): runs killed before any row.
- Standard EM would be hopeless here; even L-BFGS-B with exact gradients needs 100–450
  evaluations per fit; the coupled search took 25–45 min per dataset on the shared machine.

### 7.3 Semi-Markov runs (stated minimum run length) — running

To cut the noise floor without weakening the coupling: every factor holds each value for **at
least m = 3 consecutive wet intervals** (runs = 3 + geometric), a fact the instruction can state
exactly (it also settles identifiability, §2, without naming the number of factors, their
timescales, their laws or the coupling). Forms `cpl1m3` (as cpl1, type-A dwell 4.5) and
`cpl8m3` (levels +0.5/−0.33, fast (4, 0.8) vs (30, 0.1), types 40/60). Fits: oracle
(`SMCoupled2(2, 4, 3)` + two binary slow factors, 96 states), `a2g` (geometric Redraw(5)²: an
agent ignoring the minimum run), `a2sm` (`SMRedraw(4, 3)`²: an agent using it). Results go to
`prototype/logs/p7_*.log` (`p7.py`).

Decision rule: build this design if the oracle's worst error over the replicates is ≤ 0.012 and
both agent proxies are off by ≥ 2× that on the coupled forms; otherwise test 3 types / larger
records before reporting that the idea cannot meet the both-models rule.

Verifier-time budget noted: the reference must run one hidden set in ≤ 600 s on 2 CPUs, so the
shipped reference needs binary slow factors, a 4-point fast grid, warm starts and the two
initialisations run in parallel (fork), or hidden sets of ≤ 30,000 intervals.

Also fixed today: `tasks/task-382828/task.toml` (slug `rainfall-tail-shape-hidden-scale`,
verifier resources equal to the agent's, no personal information) and `solution/solve.sh`
(gauge paths); Dockerfile comments.

### 7.4 Semi-Markov results, and why the coupled block changed twice (2026-10-14, afternoon)

`p7.py` (fast runs not cut by type changes, **shared** 4-point fast grid, 96 states):

| Form, rep | oracle | a2g (geometric 5-pt × 2) | a2sm (semi-Markov 4-pt × 2) |
|---|---|---|---|
| cpl1m3 0 / 1 | 0.0995 / 0.113 | 0.085 / 0.115 | 0.109 / 0.132 |
| cpl8m3 0 / 1 (fast SD 0.8) | 0.117 / 0.120 | 0.087 / 0.108 | 0.123 / 0.128 |
| cplBm3 0 (fast SD 0.5) | 0.108 | — | 0.142 |

The "oracle" itself was +0.008 to +0.020 on four of five replicates: a shared grid cannot carry a
wide and a narrow fast law at once, and the geometric oracle with type-specific values (§7.2) had
not shown that bias. Independent models were off by −0.015 to +0.042, i.e. the coupling lever is
large, but a biased reference cannot be shipped.

**Design settled on (`gen5.py`, `pjg3.SMCoupled3`, now in the generator and the reference):** the
storm type changes only when a new fast run starts (a type visit is a geometric number of fast
runs), each type has its own level, fast run-length rate, fast law and 4-point value grid; both
factors hold every value for at least 3 intervals. Exact likelihood, 24-state block, gradient
checked. `p8.py` (n = 40,000, oracle = true structure started at the truth):

| Form (fast SD type A / B, dwell A / B, levels) | rep | oracle | a2g | a2sm |
|---|---|---|---|---|
| s1: 0.6 / 0.15, 4.5 / 25, ±0.4 | 0 | 0.105 | 0.0895 | 0.114 |
| s2: 0.5 / 0.15, 5 / 25, ±0.4 | 0 | 0.106 | **0.132** | **0.147** |

More replicates and forms s3 (rare wide type, SD 0.7/0.10) and s0 (uncoupled control) running.

**Reference (`solution/estimate.py`, v1):** stage 0 plain GPD → stage 1 one semi-Markov fast
factor (4 free values, free law, runs ≥ 3) → stage 2 slow binary factors by BIC (≤ 3) → stage 3
storm-type coupling (2 initialisations, parallel on 2 CPUs via fork, at most 2 slow factors kept
with the coupled block) accepted by BIC. L-BFGS-B with the exact gradient and an early stop once
ξ is stable. Speed work: the per-block allocation in the numba axis loop was hoisted (large win);
`fastmath`. Timing on this loaded PC: uncoupled dev record 669 s before the stage-3 trim (BIC
rejected the coupling there, ξ −0.006); coupled dev record 156–214 s. The generator was then
switched to the synchronised design and the dev records regenerated; re-timing running.

Second replicates (`p8`, same forms): s1 rep 1 oracle 0.105, a2g 0.101, a2sm 0.120; s2 rep 1
oracle 0.111, a2g 0.114, a2sm 0.146. Over the four coupled replicates: oracle +0.005 … +0.011,
a2sm +0.014 … +0.047, a2g −0.010 … +0.032. Reference v1 on the regenerated (synchronised) dev
records: gauge_1 (ξ 0.11) 0.120 in 460 s, gauge_2 (ξ 0.07) 0.072 in 311 s; its own uncoupled
stage gave 0.167 on gauge_1 (the `single_fast` trap is +0.06 there).

**Open point:** the correct-structure model is +0.005 … +0.011 on coupled data. Suspected cause:
a 4-point grid for a normal fast law of SD 0.5–0.6 (its tails go into ξ). Check launched but not
finished (`p9_s2.log`: oracle with 4 / 5 / 6 grid points on the same data; `p9_s2d.log`: data
whose fast law is itself a 4-point law, so the reference class contains the truth). If the grid
is the cause: use 5 points, or give the hidden records 4-point fast laws (hidden, legitimate), or
both. Also unfinished: `p8` forms s3 (rare wide type) and s0 (uncoupled control), reps 2.

### 7.5 State at the end of session 2 (2026-10-14, evening) and what to do next

Done: generator (synchronised design, provisional SPECS: 3 dev + 6 hidden), reference v1
(two slow factors at most, coupling stage trimmed; re-timing on gauge_1 / hidden_1 was cut
short: stage 2 reached 97 s at n = 28,000), verifier, `task.toml`, `solve.sh`, controls,
`run_controls.py`, `calibrate.py`, `install_data.sh`, facts checklist. Not done: data not
installed in the task folder; no controls run; no calibration; no blind trial; no README; no
`solution/evidence`; `tools/make_upload.py` not run.

Next steps, in order:
1. Finish the grid check (`run_p9.sh`, logs `p9_*.log`) and the `p8` replicates; decide KF (4 or 5)
   and the fast laws of the hidden records; if needed set `Fast(KF=5)` / `CoupledFast(KF=5)` in
   `estimate.py` (states 30 instead of 24; re-time).
2. Re-time the reference on the largest hidden record (n = 46,000) on a quiet machine; target
   ≤ 400 s on 2 CPUs (fork parallel inits). If over, cut the hidden sizes to 34,000–40,000.
3. Freeze SPECS (6 hidden: two-type coupling of both kinds, a rare wide type, a 3-type set, a
   reversed-level set, an uncoupled set with 3 slow factors), `install_data.sh`, build the
   verifier image, `run_controls.py` (all 22 controls), then `calibrate.py` for the reference and
   the traps (≥ 10 replicates per hidden set; `single_fast`, `indep2_sm`, `indep2_geo`,
   `indep3_sm`, `ar2`, `kstate_bic` must fail every replicate at the chosen tolerance).
4. Tolerance rule: smallest multiple of 0.005 ≥ 1.25 × the reference's worst error; write the
   arithmetic in `test_state.py` and the README.
5. Blind trials on Opus 5.5 (quick low, careful high) in a sandbox outside the repository with
   the facts-based brief; both must fail. Then README, `ship_evidence.py`, `make_upload.py`.
K-state HMM, single fast factor + slow (the reference without coupling), two independent factors
geometric / semi-Markov, richer sieve, two latent AR(1); positive variants with 3- and 5-point
grids; exploits and contract probes), `run_controls.py`, `calibrate.py`,
`provenance/install_data.sh`, and the facts checklist `docs/task-382828/instruction-facts-checklist.md`
(tolerance and hidden sizes provisional).

## 8. Session 3 (2026-10-15, laptop i5-7200U 2 cores / 8 GB, Fable 5.1 xhigh): finishing the build

Machine: WSL Docker has 4 CPUs and about 3 GB; Harbor 0.24.0; `.venv` is Python 3.12.10 with the
grading versions of numpy / scipy / numba / pandas (the images use 3.11; the generator uses only
numpy's RNG, so the data are identical). Scratch outside OneDrive and the repository:
`C:\Users\abdul\.calib_tmp\xi382828\` (logs, run scripts); blind-trial sandbox `C:\Users\abdul\blind828\`.
Speed: one 96-state gradient evaluation costs about 0.5 s at n = 6,000, so an oracle fit at
n = 40,000 takes about 17 min here (the office PC did it in 7–9 min).

### 8.1 Found on arrival

- The grid check never ran: `p9_s2.log` and `p9_s2d.log` are empty; `p8` forms s3 and s0 have no
  rows. The run scripts point at the office PC path (`TB-tasks/.calib_tmp`).
- `p8` already shows the two-mistake control problem: `a2g` (two geometric 5-point factors, i.e.
  an agent that ignores the stated minimum run) is −0.010 … +0.032 over the four coupled
  replicates, so at a tolerance near 0.015 it passes about half of the replicates by chance,
  while `a2sm` (the same with runs ≥ 3) is +0.014 … +0.047. Its mechanism, read from the fitted
  structures: on s2 the fixed two-factor model abandons the fast factor (fitted "fast" dwell 38)
  and reads the within-storm variation as tail (+0.047); on s1 it keeps a fast factor at dwell 8
  (+0.014 … +0.020). Reviewer rule B1.7 wants every crux-free control, including two-mistake
  combinations, to score 0 on the real hidden sets and to fail the joint replicates.
- `ref_gauge_1.log` (v1): the stage-1 fast factor latched onto the storm-type regime (dwell 69–116,
  ξ 0.19) and the coupled inits were derived from that dwell. Fragile.

### 8.2 Changes

- `p10.py` (prototype): grid check and replicates with the **shipped** engine and the shipped
  generator (oracle = `CoupledFast(KT, KF)` + one `Binary` per slow factor, started at the truth;
  `ref` = the shipped search; traps from `controls.py`). Queues `queueA.sh` (s2 reps 0–2 with
  KF 4/5/6) and `queueB.sh` (s2d, s3 + indep2_geo + indep2_sm, s0) in the scratch dir.
- Generator: law kind `four` (symmetric 4-point law) added.
- **Reference v2** (`solution/estimate.py`): structure search on the first `N_SEARCH = 20,000`
  intervals (stage 0 GPD; stage 1 one fast factor from two run lengths 4 and 20, best
  likelihood; stage 2 slow binaries by BIC; stage 3 three coupled initialisations: fast runs
  (4, 20) with the wide type above or below the calm one, and (6, 40)), the coupled model kept
  when its prefix likelihood is at least the uncoupled one's (it nests it), then one warm-started
  fit of the chosen structure on the whole record. `KF` and `N_SEARCH` are module constants
  (env `ESTIMATE_KF`, `ESTIMATE_NSEARCH`). A smoke test with a 4,000 prefix showed why the
  decision must not be BIC on the prefix: BIC rejected the coupling at that size and the full fit
  without it gave 0.141 for ξ = 0.09.
- Controls: `ref_fine` / `ref_coarse` now move `KF` by ±1; new positive variant `ref_full`
  (search on the whole record). `run_controls.py` expects it to pass.
- New evidence scripts: `calibration_table.py` (tolerance rule 1.25 ×, multiple of 0.005; joint
  pass rates), `ship_evidence.py`, `grade_trial.sh`, `harbor.sh`, `blind_trials/brief_v1.md`
  (facts brief for the trials; tolerance 0.015 and sizes 36,000–46,000 provisional).
- `tests/test_state.py` docstring: rule 1.2 → 1.25 (the constant itself is set after calibration).

### 8.3 Results of session 3 and state at its end (2026-10-15, 11:10; laptop shut down)

Grid check with the shipped engine and generator (`prototype/logs/p10_*.log`; n = 40,000,
ξ = 0.10, oracle = true structure started at the truth, 4-point grid):

| Form | rep | oracle (KF = 4) | note |
|---|---|---|---|
| s2d (fast law = 4-point law: the reference class contains the truth) | 0 | **0.1150** (+0.015) | fitted type-B dwell 84 (true 25), slow 936 / 1059 (true 400 / 3000); 185 evals, 742 s |
| s2 (normal fast laws, SD 0.5 / 0.15, dwell 5 / 25) | 0 | 0.1021 (+0.002) | 333 evals, 1,299 s with three fits sharing two cores |

**Reading.** The 4-point grid is not the cause of the oracle's upward errors (+0.005 … +0.011
in §7.4, now +0.002 and +0.015): with the exact class the error is as large. The cause is the
low information of a fast, wide type-A factor (runs of 3–5 intervals, each depth carrying GPD
noise of log-SD about 1.2): run boundaries are diffuse, the MLE of ξ is noisy (SD about 0.007)
and so far always positive (7 of 7 coupled replicates over §7.4 and today). The KF 5 / 6 fits were
stopped as no longer decisive. **The decision on KF is "4" for now; the law of the hidden fast
factors stays normal.** Not run (killed at shutdown): s2d rep 1, s3 (oracle4, indep2_geo,
indep2_sm), s0, and every `hmm_free` fit (`queueB.sh`, `queueC.sh` list them; `run_p10.sh` is the
runner, paths are the laptop's and must be edited for the office PC).

**Open design risk (decide before calibrating).** A phase-expanded free-transition K-state chain
for the fast factor times two slow binaries (`hmm_free`, K = 6 or 8 in `controls.py`) is what a
careful agent writes from the stated model, and a free chain can represent a two-cluster regime
(type A values with fast within-cluster transitions, type B values with slow ones). If it lands
within ±0.015 on coupled data, the storm-type coupling is representable and the hidden form must
change (candidates noted in §8.4). Its smoke test at n = 3,000 gave 0.0085 (degenerate at that
size; not informative). Also still unmeasured: `indep2_geo` on the synchronised forms (it passed
about half of the §7.4 replicates by chance).

### 8.4 Next steps (resume here)

1. On the office PC: pull; edit `prototype/run_p10.sh` (repo path, scratch path, Python) and run
   the stopped items: `p10.py s2d 0 2 40000 hmm_free`, `p10.py s2 0 1 40000 hmm_free`,
   `p10.py s3 0 2 40000 oracle4,indep2_geo,indep2_sm,hmm_free`, `p10.py s0 0 2 40000 oracle4,
   indep2_geo`, `p10.py s2d 1 3 40000 oracle4` (two at a time; each oracle fit 7–9 min there).
2. Decide: if `hmm_free` fails every coupled replicate by ≥ 0.02 and the oracle's worst error
   over the replicates is ≤ 0.012, keep the design; else change the hidden form. Candidates, in
   order of promise: (a) the fast factor's law and run length depend on the product of two slow
   factors (season × year), which an agent models as independent binaries and a free fast chain
   would need K ≥ 12 to encode; (b) a slowly varying width of the fast law (a 3–4 level
   "storminess" process the reference fits as the type regime with a scaled grid); (c) three or
   more types with distinct laws and dwells. Test each with `p10.py` (oracle vs `hmm_free`,
   `indep3_sm`, `indep2_geo`) before building.
3. Then the build as listed in §7.5 steps 2–5 with reference v2 (`solution/estimate.py`): re-time
   on the largest hidden record (target ≤ 400 s on 2 CPUs; `N_SEARCH` prefix and the
   likelihood-based coupling choice are new, see §8.2), freeze `SPECS`, `install_data.sh`, verifier
   image, `run_controls.py` (now 25 controls incl. `ref_full`, `hmm_free`, `hmm_free8`),
   `calibrate.py` (≥ 10 reference replicates per set, ≥ 4 per trap), `calibration_table.py`
   (rule 1.25 ×, multiple of 0.005), blind trials on Opus 5.5 with
   `evidence/blind_trials/brief_v1.md` and `TRIAL_PROMPT_TEMPLATE.md` (sandbox outside the repo,
   graded by `grade_trial.sh` in WSL), README, `ship_evidence.py`, `harbor.sh`, `docs/REVIEW_CHECKS.md`
   item by item, `tools/make_upload.py 382828`.

## 9. Session 4 (2026-10-15, office PC i5-6500 4 cores / 16 GB, Fable 5.1 xhigh): the 2-type design falls

Scratch: `C:\Users\abdul\.calib_tmp\xi382828\` (logs, run scripts, provisional data); Docker in WSL
4 CPUs / 7.8 GB; both images built (pip layers cached). `run_p10.sh` edited for this machine
(`queueD.sh`, `queueE.sh` = the stopped items of §8.4 step 1, two at a time).

### 9.1 Results (n = 40,000, true ξ = 0.10; `prototype/logs/p10_*.log`)

| Form, rep | oracle (true structure) | hmm_free (free 6-state fast chain × 2 slow binaries) | indep2_geo | indep2_sm |
|---|---|---|---|---|
| s2 0 | 0.1021 (+0.002) | **0.1020 (+0.002)** | — | — |
| s2d 0 | 0.1150 (+0.015) | **0.1095 (+0.010)** | — | — |
| s2d 1 | (running) | **0.1043 (+0.004)** | — | — |
| s3 1 | 0.1093 (+0.009) | (running) | **0.1059 (+0.006)** | (running) |

**Reading (decision of §8.4 step 2: change the hidden form).** The factorial HMM with a free
phase-expanded 6-state chain for the fast factor represents the two-cluster regime (type-A values
with fast within-cluster transitions, type-B values with slow ones) and is as accurate as the
oracle on every coupled replicate finished so far; on s3 rep 1 even the fixed two-factor geometric
model is within +0.006. The §8.3 risk is real: a 2-type coupling is representable by the natural
general-HMM reading of the stated model.

Also found:
- **Reference v2 on 3-type data is biased.** On the provisional `hidden_3` (3 types, n = 46,000,
  ξ = 0.06) the reference (2-type coupled model) gives 0.0821 (+0.022) in 353 s in the verifier
  image at 2 CPUs: the middle type is merged and the slowest type is read as a slow factor. The
  reference must carry a 3-type candidate if the hidden records have 3 types.
- **Sparse engine** (`prototype/engine_s.py`): transitions as fixed-pattern CSR (phase-expanded
  factors have one non-zero per row except at the last phase); identical log-likelihood and
  gradient to the dense engine (diff ≤ 2e-8), but only 1.3–1.5× faster: the transition matvec is
  not the dominant cost (emissions, per-state loops and the per-axis skip propagations are).
  Chunked two-thread E-step added (`_estep_par`, each chunk started from the stationary law;
  log-likelihood differs from the exact one by the boundary term, −0.004 at n = 6,000); speed-up
  to be measured on a quiet machine. New component `SeasonCoupledFast(KS, KT, KF)`:
  season regime (KS levels, changes at fast-run starts) that shifts the level and multiplies the
  width of the type-coupled fast factor; gradient checked against finite differences (rel 3e-5).

### 9.2 Candidate hidden forms under test (`prototype/p10b.py`, `queueF.sh`, `queueG.sh`)

- **t3** (= provisional hidden_3): three types, levels +0.5 / 0 / −0.5, fast dwell 4.5 / 10 / 40,
  fast SD 0.60 / 0.35 / 0.10, type runs 30 / 14 / 4, probabilities 0.3 / 0.4 / 0.3, two slow
  factors (400, 3000). Oracle = `CoupledFast(3, 4)` + 2 binaries (144 states).
- **b1**: two types as s2 (levels ±0.4, dwell 5 / 25, SD 0.50 / 0.15) × three seasons (visit =
  40 fast runs ≈ 500 intervals; level shifts +0.3 / 0 / −0.3; **width multipliers 1.5 / 1.0 /
  0.6**, i.e. six distinct fast widths 0.75 / 0.5 / 0.3 and 0.225 / 0.15 / 0.09) + one year
  factor (3000). Oracle = `SeasonCoupledFast(3, 2, 4)` + 1 binary (144 states). **b2**: the same
  with multipliers 1.3 / 1.0 / 0.7.
- Agent proxies: `hmm_free` (K = 6), `hmm_free8` (K = 8). Rationale: a free chain represents any
  finite set of (value, dynamics) regimes with enough states; the wall must be the number of
  width regimes (≥ 4–6 widths need K ≥ 12–18, beyond what an agent fits in 600 s at n = 46,000
  and beyond what BIC on a parameter-hungry free chain selects), while the structured reference
  stays at 144 states.
