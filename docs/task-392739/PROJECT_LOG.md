# Task 392739 — project log

Slot 392739 (claimed by the author on the platform). Earlier designs under this ID (Hawkes family; overcomplete ICA,
commit 7e5e583; prevalent-cohort progression, deleted in 01cb39e, never uploaded) are not reused.

## 1. Candidate: periodic homogenization of high-contrast media (research, 2026-10-28)

Brief from the author: estimate the effective conductivity tensor of periodic heterogeneous media from the cell problem
$-\nabla\cdot[a(e_j+\nabla\chi_j)]=0$, analytic + offline ground truth, 4-6 held-out cases, no trials.

### 1.1 Similarity

- Public repo (live listing 2026-10-28, `tasks/mathematical-sciences/*`): no homogenization / effective-property task.
  Closest: `amr-poisson-optimize` (variable-coefficient Poisson, 1e4-contrast inclusions with necks; objective = solver
  speed + residual), `bie-rank-structured` (new since the 10-24 audit; volume integral equation, solver complexity).
  Different objective; moderate risk only if the design reuses "high-contrast inclusions + fast solver".
- Our 24 tasks: none related.

### 1.2 Plain candidate rejected

A stated coefficient field + cell problem + effective tensor is a textbook computation (FFT / FV / FEM + refinement);
HARDENING_PRINCIPLES §1 predicts both pass5 models solve it.

### 1.3 Refinement studied: pixel checkerboards at high contrast (corner singularities)

Literature (read): Helsing, "The effective conductivity of arrays of squares: large random unit cells and extreme
contrast ratios", arXiv:1106.1767 (JCP 2011) and "The effective conductivity of random checkerboards", JCP 230 (2011)
1171-1181 — random checkerboards at high contrast are "a classic problem in materials science"; corner fields "may just
barely be square integrable"; slow mesh convergence; FEM (Chen & Schuh, PRE 80 (2009) 040103) shows one percolation
threshold where the continuum has two. Exact relations used (Milton, Theory of Composites, ch. 3.2, 8.7, as quoted by
Helsing eqs. 47-50): phase interchange $\sigma^*(\sigma_2,\sigma_1)=\sigma_1\sigma_2\sigma^*/\det\sigma^*$; ordered
checkerboard $\sqrt{\sigma_1\sigma_2}$; square array of squares at $p=0.25$:
$\sigma_1\sqrt{(\sigma_1+3\sigma_2)/(3\sigma_1+\sigma_2)}$. Four-phase checkerboard (Mortola-Steffé conjecture, proved by
Craster-Obnosov and Milton 2001): explicit formula not retrieved, not used.

Probes (`dev/task-392739/proto/`, 2x2 checkerboard, relative error vs $\sqrt{\kappa}$):

| method (512 cells per period) | contrast 1e2 | contrast 1e4 |
|---|---|---|
| FV, harmonic face means (`fv_probe.py`) | -30 % | -91 % |
| Q1 FEM primal, upper bound (`q1_probe.py`) | +36 % | +959 % |

Certified truth (`bounds_hp.py`): primal $Q_p$ FEM on a geometrically graded tensor mesh = Loewner upper bound; the same on
$1/a$ mapped by 2D duality $A^*(a)=(R\,A^*(1/a)R^\top)^{-1}$ = lower bound. Results (`sweep1.log`):
- contrast 10, p=4, L=12: gap 1.3e-5 (9 s); square array $p=0.25$, contrast 100: errors 3e-7.
- contrast 100: gap 9e-3 (L=12), 9e-4 (L=16) — the bounds cross beyond L~16 (q=0.2) and break at q=0.1: element aspect
  ratios ~1e12-1e16 exhaust double precision. Contrast 1e4: no usable bracket (gap > 200 %).
- So certified truth is limited to contrast <~ 100 at ~0.2-0.5 % on 4x4 cells (random 4x4, contrast 100, L=13: gap 4.4e-3,
  217 s).

### 1.4 Decisive finding: the duality geometric-mean shortcut defeats the crux

`shortcut_test.py`, random 4x4 pattern (seed 1, p=0.5, contrast 100), errors vs the certified midpoint:

| uniform Q1, elements per pixel | primal | dual (Q1 on 1/a, duality) | geometric mean of the two |
|---|---|---|---|
| 16 | +56 % | -38 % | -1.5 % |
| 64 | +37 % | -28 % | -0.7 % |
| 128 | +30 % | -24 % | -0.5 % |

The primal and dual errors mirror each other (2D Keller-Dykhne-Mendelson duality), so their geometric mean cancels the
corner error to first order. The Wiener (series-parallel) geometric mean is -3.4 %. With truth certified only to
~0.4 %, a fair tolerance is >= ~1 %, which the shortcut passes. `complex_test.py`: for complex (lossy) contrast the
geometric mean is exact to 4 digits on both exact cases (structural, not variational); near the plasmonic band
($\sigma_2=-2+0.1i$) even the graded reference is 13-29 % off, so no truth there.

Second pattern (seed 7, p=0.375): see 1.5.

Also: the graded hp-FEM bracket (the "expert method") took about 30 minutes to write in this session, so a frontier model
can plausibly write it too.

**Conclusion:** the forward 2D effective-tensor task (any of: smooth inclusions, pixel checkerboards, high or complex
contrast) does not have a crux that survives cheap, discoverable methods at a tolerance the truth can support. Not
submission-worthy as designed.

### 1.5 Second pattern (near percolation)

Seed 7, p=0.375, contrast 100, anisotropic (truth midpoint xx 5.0785, yy 2.8497, xy 0.0194; gap 4.3e-3 at L=13, 313 s):
geometric-mean errors xx +3.7 % / +1.8 % / +1.2 % and yy -1.7 % / -0.8 % / -0.6 % at 16 / 64 / 128 elements per pixel
(primal +32..63 %, dual -22..-34 %); Wiener geometric mean +51 %. The shortcut's error shrinks by about 0.7x per mesh
doubling, so with refinement or extrapolation it lands near 1 %, the smallest tolerance the truth supports: at best a
hairline separation, which CLAUDE.md forbids. Verdict of 1.4 unchanged. Log: `dev/task-392739/proto/shortcut_seed7.log`.

## 2. Option 1: inverse homogenization (author's choice 2026-10-28: "go with option 1 properly"; Claude writes instruction.md)

Idea: the microstructure is hidden; the program receives a measured effective admittivity spectrum over a frequency
window (phase admittivities known) and must predict the DC effective conductivity (an extrapolation below the window).
Theory: Bergman-Milton spectral representation $F(s)=1-\sigma^*_{ee}/\sigma_1=\int_0^1 d\mu(z)/(s-z)$, $\mu\ge0$,
$s=1/(1-h)$, $h=\gamma_2/\gamma_1$. Identifiability is certified exactly by an LP over all positive measures (any
two-phase composite) consistent with the data within 3 noise sd (`spectral_proto.py: lp_bounds`).

### 2.1 Continuum pixel composites (`spectral_proto.py`, `estimators_proto.py`, FEM-network proxy)

Contrast 100, eps2/eps1 = 4, 30 frequencies over 3 decades from w_min. LP half-width: w_min 1 -> 0.05-0.07 %, 3 -> 0.2-0.4 %,
10 -> 3-6 % (noise 1e-4). Stieltjes NNLS ~0 error; Cole-Cole / Havriliak-Negami 0.1-9 %, AAA rational 0-5 %. Dropped:
continuum data cannot be generated to 1e-4 near DC with the graded FEM (accuracy ~1e-3 at |h| ~ 50-100, section 1.3).

### 2.2 Random two-phase RC bond networks (`network_proto.py`, `network_run2.py`; log `network_run2.log`)

Exact truth (finite network, generalized eigendecomposition / sparse solve). L = 20 periodic square lattice, contrast 1e4,
eps2/eps1 = 3, bond fraction 0.45-0.55. Relative DC errors (xx / yy), seed 11 p 0.5 w_min 10 noise 1e-4: LP +-0.4/0.5 %;
Cole-Cole -2.2/-10.7 %, HN -2.2/-3.1 %, Maxwell-Garnett -60/-84 %, Bruggeman +3.8/-0.3 %, AAA -0.8/-4.2 %, positive DRT
0.0/0.0 %, Stieltjes 0.0/0.0 %. Across seeds 11-14 and w_min 10-30:
- positive DRT with a wide tau grid (RC Foster admittance, the standard impedance-spectroscopy tool) passes most cells
  (<= 0.7 %) but fails some: -6.3 / -8.5 % (seed 13, w_min 20/30), -3.1 % (seed 14), -100 % (seed 12 yy: DC term traded
  against long-tau terms); DRT limited to the window's tau range: +53 % / +237 % on seed 14;
- the Stieltjes fit (relaxation times confined between the two phases' own, $\tau\in[\varepsilon_2/\sigma_2,\varepsilon_1/\sigma_1]$)
  stays <= 0.2 % everywhere; LP half-widths 0.3-1.5 % at w_min 10-20 (noise 1e-4), up to 4.7 % at seed 14 w_min 30.

Assessment: scientifically sound (exact truth, certified identifiability, outcome-based). Crux = the composite's
relaxation spectrum is confined to the interval between the phases' relaxation times (Bergman-Milton); every generic fit
(parametric relaxation, EMA, rational, positive DRT) matches the window within noise but extrapolates differently
("misleading self-check"). Risk: an agent that imposes the confinement (or recalls the Bergman representation) solves it;
positive DRT alone passes a majority of cells, so difficulty rests on several datasets with weight in the unmeasured band.

### 2.3 Hardening (author: "harden first, ~45 min", 2026-10-28)

`harden_sweep.py` (log `harden_sweep.log`): bond networks near p_c and correlated "islands" (thresholded Gaussian
field), contrast 1e4, w_min 10-100, noise 1e-4 / 3e-5, positive DRT wide / window-limited / ridge (ridge variant broken:
NaN, discrepancy never met; not pursued). Same-contrast DC target: where the LP certificate is tight (islands, +-0.2-2 %)
every DRT variant is right; where DRT fails (bond near p_c, +44..+425 %) the certificate widens (+-2-48 %). Positive DRT
(RC Foster form) is nearly the Stieltjes class, lacking only the relaxation-time confinement, so it cannot be defeated on
an identifiable DC-extrapolation target. **Dropped.**

Cross-property target (`cross_target.py`, `cross_aaa.py`; logs alongside): data at contrast 1e4 over a window, predict
the DC conductivity at another phase-2 conductivity (contrast 100 or 1000). Bond networks p 0.47-0.53, L 24:
- LP half-width: <= 0.1 % at contrast 100; 0.1 % (w_min 10) and 0.7-1.8 % (w_min 30) at contrast 1000;
- Stieltjes NNLS <= 0.6 %; frequency-domain fits (DRT, Cole-Cole, HN) cannot express a change of phase conductivity;
- Maxwell-Garnett -4..-69 %; Bruggeman -26..+12 % (passes some components); AAA rational in the contrast variable
  -10..+10 % at contrast 1000 / w_min 30 (passes others); islands are EMA-like (Bruggeman <= 2 %): excluded.
**Adopted**: target = DC effective conductivity at a stated new phase-2 conductivity (contrast 500-2000), bond networks
near percolation, window starting at w_min ~ 30.

### 2.4 Frozen specification (v1, before generating the shipped files)

- Medium: periodic two-component admittance network (square lattice bond network, L x L, L in {20, 24, 28}, each bond phase 2
  with probability p in [0.46, 0.54], otherwise phase 1). Geometry and p are not disclosed (identifiability is certified for
  every two-component medium, so no class restriction is needed).
- Phases: admittivity $\gamma_q(\omega)=\sigma_q+i\omega\varepsilon_q$; $\sigma_1=1$, $\varepsilon_1=1$ (units: $\omega$ in
  $\sigma_1/\varepsilon_1$); $\sigma_2/\sigma_1\in[3\cdot10^3,3\cdot10^4]$, $\varepsilon_2/\varepsilon_1\in[2,5]$ (given per dataset).
- Data: effective admittivity $Y_{xx},Y_{yy}$ at 40 log-spaced $\omega$ over 3 decades from $\omega_{min}\in[25,40]$; each real and
  imaginary part with independent Gaussian error, sd $10^{-4}|Y|$.
- Target: DC $\sigma^*_{xx},\sigma^*_{yy}$ when phase 2's conductivity is $\sigma_2'$ (contrast 500-2000, given in `query.json`).
- Truth: exact network solve (independent of every estimator). Identifiability: LP certificate per dataset.
- Deliverable: `/root/estimator/predict.py --data-dir --output`, six -> five additional datasets; relative-error bound from the
  rule in the README.

### 2.5 Build started, then stopped by the spec validation (2026-10-28)

Written: `tasks/task-392739/tests/generate_data.py` (sparse exact network solves; matches the prototype eigen-network to
1e-12), `solution/predict.py` (Stieltjes NNLS), `tests/test_state.py` (393474 verifier with the new contract, TOL_REL
placeholder rule), `task.toml`, `solution/solve.sh`, Dockerfiles copied from 393474. Not written: instruction.md, README.md,
environment data, evidence, zip.

`dev/task-392739/evidence/validate_specs.py` (log `logs/validate_specs.jsonl`; 4 realisations per hidden spec, target
contrast 600-2000; note: the LP bounds are returned in swapped order, so the printed half-widths carry a minus sign and the
`lp_contains` flag is wrong; magnitudes are right): reference <= 0.62 %; LP half-width <= 2.3 %; Maxwell-Garnett -16..-77 %
everywhere; Bruggeman fails most datasets (one shipped spec, hidden_3, within 0.6 %); **AAA rational fit in the contrast
variable within 3 % on every shipped seed** (worst +2.8 %, others up to +14.9 % on non-shipped realisations).

`target_side_test.py` (log `logs/target_side_test.log`): target contrasts 0.03-0.3 (other side of the spectral support)
are not identifiable (LP +-9 % to +-1300 %); targets 3x above the measured contrast give LP +-3..+-180 % while AAA misses by
2-107 %. Conclusion: wherever the data identify the target, a generic analytic continuation in the contrast (AAA) is close to
the identified value; positivity only adds robustness. With the homogeneity insight (Y = gamma1 f(gamma2/gamma1)) a generic
solver passes. **The cross-property design is not hard enough as specified.**

Possible repair (not prototyped): make one phase property unknown (e.g. eps2), so the contrast variable h is not computable
from the inputs; only the Stieltjes positivity can identify the missing property (generic rational fits are consistent for
any value). Certificate = union of LP bounds over the feasible values of the unknown property.

### 2.6 Fix attempt: one phase property withheld (author: "try the fix", 2026-10-28)

- eps2 withheld (`unknown_eps2_test.py`, log `logs/unknown_eps2_test.log`): positivity pins eps2 exactly (LP-feasible set a
  single grid point), but the DC target does not depend on it: AAA with eps2 off by -20..+50 % has the same error as with
  the true value. Useless.
- eps1 withheld, varied per dataset in [3, 8] eps0 (generator and `solution/predict.py` updated: joint chi-square scan over
  eps1 + NNLS Stieltjes fit; 3-5 s per dataset). `validate_v2.py` (log `logs/validate_v2.jsonl`, 3 realisations per hidden
  spec): reference <= 2.7 %; joint profile certificate (Delta chi2 <= 6) within +-3 % except hidden_4 (-1.3..+7.4 %, seed 204);
  AAA with eps1 at the range midpoint -26..+35 % on hidden_1/2/4; AAA with the true eps1 passes (crux isolated); Bruggeman
  with eps1 fitted fails most (-52..+92 %).
- **Defeated** by a generic trick (`h1_trick_test.py`, log `logs/h1_trick_test.log`): choose eps1 so that a free AAA fit in
  the contrast passes through the homogeneous point A(1) = 1, then extrapolate. eps1 recovered to 1-8 %; target within 3.5 %
  on hidden_1/2/3/5 (all shipped seeds within 6.4 %), fails only on hidden_4 (-3..-16 %). The certificate needs a tolerance
  of about 10 %, so this shortcut passes the shipped suite.

### 2.7 Conclusion for this family (2026-10-28)

Every variant (forward cell problem, pixel checkerboards, same-contrast DC extrapolation, cross-property target, withheld
phase property) runs into the same structural limit: the scored quantity is a value of an analytic (Stieltjes) function, and
wherever the data determine it within a fair tolerance, a generic method (duality geometric mean; positive DRT; AAA rational
continuation; AAA + the normalisation A(1) = 1) recovers it too. The expert structure only adds robustness at the margin, so
no design here makes both pass5 models fail by a wide margin. Recommendation: stop this family for slot 392739. Files in
`tasks/task-392739/` are an unfinished build (no instruction, README, data, evidence or zip) and are not to be uploaded.

## 3. New topic research (author 2026-10-28: "research a different topic properly, keeping this lesson in mind")

### 3.1 Evidence base (what broke both pass5 models)

Platform records: #381730 v5, #393413 and #393474 broke both roster models (393474: Pass@1 average reward 0). Common recipe:
(1) a hidden persistent exogenous level of unstated form with stated bounds; (2) an observation process that hides events,
so the exact likelihood is intractable and the correct method is latent-event data augmentation (every shortcut biased);
(3) endogenous feedback (branching matrix) as the scored quantity. Families solved by models or beaten by generic
methods: fully stated tractable likelihoods (#393490 v1, #382876 v1/v2), hidden smooth nuisance functions (#393492,
#393490), NPMLE frailty + event-triggered visits (#393492 v2), Stieltjes / analytic-continuation targets (section 2).
The research report `reports/Statistics task ideas agents fail.md` (2026-10-13) found no clean survivor among 17 candidates
and named non-identifiability as the main killer of hidden-form designs; its survivors all left a generic route open.

### 3.2 Candidate: epidemic transmission matrix under contact-tracing-dependent detection

Multi-type epidemic branching process (age groups), importations scaled by a hidden persistent level; detection depends on
the latent genealogy: offspring of a detected case are found by tracing with probability pi1, every other infection by
symptoms with probability pi0; the line list does not record how a case was found; undetected infections still transmit.
Score: the true transmission (next-generation) matrix and its spectral radius. New mechanism (genealogy-dependent
ascertainment) in a new domain; difficulty principle of 3.1. Real-world basis: contact tracing inflates apparent transmission
clustering in line-list analyses.

Prototype (`dev/task-392739/proto2/tracing_proto.py`, logs `tracing_proto_seed{1,2}.log`; K = 2, 730 days, ~3000 infections,
~1100 detected; pi0 0.25, pi1 0.75; generation interval gamma(3, mean 6 d); level: Markov switching, lognormal):
standard multi-type Hawkes EM on detected cases (known kernel, constant importation): spectral radius 0.83 / 0.67 vs true
0.55, entries +0.05..+0.22; rescaling by the mean detection rate: entries -0.32..+0.69. Both shortcuts miss by several times
any fair tolerance. Open: identifiability (precision of the latent-augmentation reference at this data size), reference
feasibility in the time limit (stochastic EM with latent undetected infections, latent detection modes and the hidden level;
393474's reference is the starting point), the generic level smoother control.

### 3.3 Go/no-go check (author: "yes please start properly", 2026-10-28)

Structure used: with genealogy-dependent detection the complete process is exactly a 2K-type linear Hawkes over
(age, detected) with B = kron(D, A), D the known detection law given the parent's status; the observed cases are the
detected block, the undetected block is latent.
- Whittle estimator on detected counts (`proto2/whittle.py`, logs `whittle_run1.log`, `diag_whittle*.log`): biased even with
  every infection observed and a constant level (entries -0.05..-0.11, importation over-estimated); diagonal spectra match the
  simulation (`check_spectrum.py`), cross-spectrum check inconclusive (8 replicates). Not pursued.
- **Information wall** (`proto2/oracle_precision.py`, log `oracle_precision.log`): the exact EM on ALL infections (detection
  and level known, K = 3, 3 years, ~6500 infections) has RMSE 0.10 per matrix entry (worst 0.17). With several infections a
  day and a 6-day generation interval each case has dozens of plausible infectors, so timing alone weakly identifies who
  infects whom (the known limitation of line-list transmission inference). The task sees 35 % of the cases and must
  impute the rest, so its precision is far worse than this oracle, and a fair tolerance would swallow the tracing bias
  (+0.05..+0.22 per entry).

### 3.4 Option 1 (score rho only), parallel streams (author: "go with option 1 properly ... maximum parallelism")

Shared benchmark `proto2/bench/` (8 outbreaks, K = 3, 4 years, rho 0.45-0.80, both level forms, pi0 0.20-0.35, pi1
0.60-0.85; `make_bench.py`). Stream A (latent-infection stochastic EM, `proto2/streamA/`): stable within ~+-0.03 when the
level is known; with the level hidden, starts rho0 = 0.35 / 0.85 end 0.14 apart on b11 (0.369 vs 0.510; 200-iteration runs
+0.13 / +0.15), and still 0.056 apart with a 4x slower level: the hidden level, the number of undetected infections and rho
trade off. Stream B (second-order comparator, `proto2/streamB/`), first dataset b11: naive 0.78, Whittle with the level
nuisance 0.58. **The hidden-level design is not identifiable at this data size.**

Fix (2026-10-28): detected importations are flagged in the line list (travel-associated cases, as in real surveillance);
undetected importations stay unseen. The level becomes observable through the flagged imports; the tracing crux is
untouched. Benchmark v2 `proto2/bench_flag/` (same outbreaks, verified identical counts; `make_bench_flag.py`); both streams
re-run on it. Task generator updated (`cases.csv` column `imported`).

Flagged benchmark results (both starts per outbreak; `proto2/streamA/SUMMARY.txt`): b11-b16 errors -0.024..+0.013, the two
starts within 0.0015 on every outbreak (without the flags, b11 gave 0.37 vs 0.51). Comparator (`proto2/streamB/`) within
+-0.024 on all 8; naive shortcuts +0.10..+0.39. The level is no longer a crux once imports are flagged, so the
`constant_importation` control was dropped; `detected_parents` (flagged imports as background, every other case caused by a
detected case) replaced it.

## 4. Build (2026-10-28)

### 4.1 Specification and data
- `tests/generate_data.py`: 3 development + 5 hidden specifications with pre-registered seeds (301-303, 401-405), 4 years each.
- **Data size tripled (all specifications, before the final suite was fixed).** The first generated suite (2,500-5,000 detected
  cases) gave both correct methods about +0.06 on hidden_1 (sampling error of a small outbreak, the same sign in two
  independent methods). The importation rates `mu` of every specification were multiplied by 3 (same seeds, same R, same
  detection), giving 7,500-15,000 detected cases; the suite was then fixed and calibrated on fresh realisations. This is a
  change of specification (data size for all files), not a replacement of a realisation; the README describes only the
  shipped suite (CLAUDE.md, Scientific validity "Baselines" rule 1). Earlier fits: `dev/task-392739/evidence/fits_v0_smalldata.jsonl`.
- Line endings: the generator first wrote CRLF on Windows (`Path.write_text`), so the image regeneration differed byte for
  byte. Fixed with `newline="\n"`; regenerated (identical values), answers re-keyed by the new SHA-256 of `cases.csv`
  (old-to-new map, no refit); `image_checks.txt`: hidden files, ground truth and development files identical.

### 4.2 Calibration and tolerance
- `dev/task-392739/evidence/calibrate.py`; every hidden spec, k = 0 (shipped seed) and seed + 1000 k. Reference 30 fits
  (k 0-5), worst |error| 0.0302 (hidden_1 k0); comparator 15 fits (k 0-2), worst 0.0495 (hidden_1 k0). Nothing selected.
- TOL_R = 1.25 x 0.0495 = 0.0619 -> 0.065 (0.005 grid). `solution/evidence/calibration_table.txt`.
- Shipped hidden sets: reference +0.032/+0.003/+0.005/-0.008/+0.000, comparator +0.049/-0.002/+0.004/+0.012/-0.015.
  Shortcuts: naive_hawkes +0.11..+0.45, rescaled_naive +0.71..+1.67, detected_parents +0.08..+0.16, tracing_ignored
  +0.04..+0.17 (hidden_4 +0.037 inside, the others outside). fixed_answer passes 2 of 5 and permuted_answer 1 of 5 (R values
  of nearby specs); both score 0.
- Generic smoother control added (EVIDENCE_BUDGET minimal set): naive Hawkes with a Gaussian-smoothed time-varying
  importation level. First run at 7 and 30 days; 30 days landed inside on three files (sign change between the widths),
  so 15, 20 and 45 days were added. Outside the tolerance on 5/5/4/3/4 files at 7/15/20/30/45 days; the zero-crossing
  width differs by file (~17 d hidden_1, ~30 d hidden_2), so no single width passes. All replay controls score 0.
- Verifier image: oracle live reward 1 (1,631 s for five datasets; errors +0.031/+0.003/+0.006/-0.018/+0.001); all 30
  controls as expected (`solution/evidence/control_results.json`); isolation exit-path check ALL PASS.

### 4.3 Instruction (AI-written, author's authorisation 2026-10-28: "You will write instruction.md")
Every sentence of `instruction.md` was drafted by Claude and must be disclosed as AI-assisted in the submission form. Later
edits by Claude: the sentence "Detection does not change transmission: detected and undetected infections cause infections at
the same rates ..."; the dataset-size sentence updated to the tripled data (7,500-15,000 detected, 1,600-4,800 imported, at
most 1.25 times the largest development dataset); the bound 0.05 -> 0.065 after calibration.

### 4.4 Not run
Trials (author's decision), local Harbor runs, profile scans, the reference on extra seeds beyond k = 5 (time).

## 5. Platform result and hardening attempts (2026-10-29)

- Platform: oracle passed; pass5 FAILED for the task's purpose: both models solved v1 (reward 1). Opus [low]: 19 min,
  47-line first-moment transfer-function Poisson fit, errors +0.001/+0.001/+0.012/-0.020/+0.004. GPT [max]: 9 min,
  lag-kernel Poisson fits blended 30/70 after its own simulations, errors +0.017/+0.003/+0.012/-0.044/+0.003. Their
  programs: `dev/task-392739/proto3/models/{opus_v1,gpt_v1}.py` (negative controls for any v2).
- Candidate A, superspreading (per-infection infectiousness, variance 2.5-5, three families; `proto3/gen_nu.py`, bench
  `proto3/bench/`): winners' errors opus -0.011/+0.004/+0.006/+0.035/+0.022, gpt -0.000/+0.005/+0.013/+0.040/+0.029.
  Rejected (no crux).
- Candidate B, unflagged importations at rate mu V(t) eta(t) with a published travel series V and hidden persistent eta
  (`proto3/gen_v.py`, `est_v.py`, bench `proto3/benchv/`): natural endogenous filter +0.220/+0.053/+0.143/+0.147/+0.289;
  exact travel-instrument estimator +0.174/-0.079 (and -0.079 with eta = 1, `benchv0/`): R weakly identified. Rejected.
- Lessons: docs/HARDENING_PRINCIPLES.md "When both models solved a linear branching task with known detection".
- Candidate C, forward + backward contact tracing (directed percolation on the infection tree, pi_back 0.6;
  `proto3/gen_bt.py`, bench `proto3/benchbt/`): winners' errors gpt +0.004/-0.031/-0.017/+0.003/-0.008, opus
  -0.013/-0.032/-0.017 (first three). The selection on detected parents and on detected imports largely cancels.
  Rejected. Conclusion: in this family the first-moment transfer-function fit is robust to every mechanism tested;
  hardening needs a new topic (or a target the first-moment model cannot produce).
- Candidate D, testing-lab capacity (first K_d specimens per day confirmed, the rest counted only and not traced from;
  `proto3/gen_cap.py`, bench `proto3/benchcap/`, 11-21 % unprocessed): winners unaware of the cap -0.040..-0.003. Rejected.
- Candidate E, free detection probabilities (`proto3/opus_free.py`, `cmp_free.py` on the shipped v1 hidden data): the
  first-moment fit +0.093/+0.047/+0.152/+0.002/-0.087 and the exact second-order fit +0.082/+0.076/+0.156/-0.029: both land
  on the same points, i.e. the data do not separate ascertainment from transmission (information wall). Rejected.
- Candidate F, superspreading variance as a second target (`proto3/cmp_nu.py`: exact second-order term
  vnu |g|^2 B diag(lambda) B^T; bench `proto3/benchss/` with a fast level): exact method V errors -25/-3/+2/-29/-21 %,
  simulation-matching attack (`attack_ss.py`) +39/+9/-13/-37/-45 %: overlapping, no fair tolerance. Rejected.
- Candidate B revisited with the import scale known (`expected_imports.csv`): the conditional-intensity filter stays
  accurate (slow eta -0.030..+0.016; fast eta -0.032..-0.005). Rejected. With mu unknown and a SLOW eta, the spline-modulated
  filter (`est_v.py endogspl40`, after fixing a bug that ignored the spline) gets v1 within +0.004: the pooled-smoother
  lesson again. Rejected.

## 6. v2 design: unrecorded importations, published travel volume, fast hidden importation factor (2026-10-29)

**Design.** No importation flag. `travel.csv` gives the daily travel volume V; importations of group i arrive at rate
mu_i V(t) eta(t), mu unknown, eta hidden (mean 1, shared by the groups, independent of V and of the epidemic, form and
time scale not stated; generated as regime switching with dwell 4-8 days or a log-AR(1) with correlation time 3-5 days).
Tracing-dependent detection as in v1. Score R.

**Why it should hold (evidence, `proto3/benchvf/`, 5 files at the v1 sizes):**
- The v1 winning method adapted (conditional intensity in the observed history, mu free, eta ignored; `est_v.py endog`):
  +0.090/+0.023/+0.011/+0.040/+0.133. Its bias grows with the importation share and the eta variance.
- Spline-modulated version (`endogspl7`): -0.067/-0.080 (v1, v2). A factor that moves within days cannot be separated
  in time from transmission acting within days.
- Exact frequency-domain method (`proto3/cmp_v.py`): -0.006/-0.003/-0.021/+0.015 (v1-v4). Mean given V exact for any
  eta; second-order importation noise rank one across the age groups (free spectrum on 10 bands); cluster spectrum of
  the six-type process. With a SLOW eta the same method was imprecise (v4 -0.072: a nearly flat likelihood between
  R = 0.63 and 0.70, profiled nll difference 0.01; `diag_v4.py`), one more reason for the fast factor.
- Latent-infection EM with V and an HMM factor (`proto3/sem_v.py`, jump rates up to 0.25/day): -0.015 on v1.
- Instrument-only estimator (travel series only, first moments): -0.079..+0.174 with mu unknown: R is identified by
  first moments given V but weakly; the second-order structure is what makes it precise.

**Specification choices (made before any method ran on the shipped files):** seeds 501-503 / 601-605; importation rates
raised for hidden_2-4 (sizes 18,500-26,600 detected) and eta log-sd 0.70 there (stationary SD/mean 0.795) because the
endogenous bias grows with the eta variance; the importation share is set by R and detection, not by mu (a first attempt
to raise it through mu changed only the sizes). Shapes as in v1 (smallest/largest singular value 0.09-0.12).
Stated bound on the eta SD set to 0.9 (law <= 0.795, realised paths <= 0.848).

**Files.** `tests/generate_data.py` v2 (LF output); `solution/estimate.py` = the Whittle method (identical likelihood to
`proto3/cmp_v.py`, checked), four L-BFGS starts in two processes; `solution/evidence/comparator.py` = latent EM (kernels
of `proto2/streamA/ref_sem.py`, driver of `proto3/sem_v.py`); `conditional.py`, `naive_methods.py`, `science_controls.py`
controls; v1 calibration and fits archived in `dev/task-392739/evidence/v1_archive/`.

**Instruction edits (Claude, disclose):** paragraph 2: columns `onset`, `age_group` only, and the new `travel.csv`
sentence; paragraph 4 rewritten: importations at rate mu_i V(t) eta(t), eta shared, form and time scale unspecified, mean
1, standard deviation at most 0.9, independent of V, transmission and detection; paragraph 5: "does not record how a case
was found or whether it was infected abroad, and infections that were not detected do not appear in it"; paragraph 7:
R between 0.4 and 0.8; 18,000 to 27,000 detected cases, at most as many as the largest development dataset; the bound
(tolerance) sentence updated after calibration.

**Specification validation, hidden_1 (2026-10-29).** Spec "a" (mu 4.2/4.8/2.4, 9,852 detected): reference -0.026 (k0),
-0.074 (k1, seed 1601); comparator -0.063 (k0). Both correct methods low on fresh realisations: the specification is
weakly informative (lowest R, fewest cases, fastest factor). Re-specified (spec, not realisation): mu x 2.5
(10.5/12.0/6.0; 24,352 detected), same seed 601; calibration of hidden_1 restarted at k = 0..3. Spec "a" records:
`dev/task-392739/evidence/v1_archive/calib_reference_hidden1_spec_a.jsonl`.

**Comparator replaced (2026-10-29).** The latent-infection EM (`proto3/comparator_em_v2.py`) was too slow on the larger
files (about 50 s per iteration; 80 iterations not converged: hidden_4 chain 0.96 -> 0.70 by iteration 60) and its
hidden-Markov factor selected slow dynamics on hidden_3 (+0.064). Shipped comparator: time-domain Kalman quasi-likelihood
(`solution/evidence/comparator.py`, prototype `proto3/kf_comp.py`): the gamma(3) serial interval as three exponential
stages, the six-type process as a linear state-space model, eta as a latent AR(1) state; prototype bench +0.021 (v1),
-0.031 (v4), about 10 minutes per file. Reference calibration so far: hidden_1 (spec b) -0.022/-0.024/+0.040/-0.033,
hidden_2 -0.000/+0.047, hidden_3 +0.021/+0.030, hidden_4 +0.007, hidden_5 +0.021.
