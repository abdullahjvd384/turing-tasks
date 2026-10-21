# Project log — slot #381775: mean true effect of a literature under selective publication of unknown form

Statistics slot. Id 381775 previously held a different task (preferential sampling, site mean),
dropped and removed in commit 2eb60e1. This is a new task on the same id: nothing from the old
task is restored or reused.

**This file names the hidden forms of G and p. It, `reports/`, `research_notes/` and
`dev/task-381775/` must not be readable by any blind-trial agent** (run trials in a sandbox
outside the repository, as for #382876).

## 0. The idea (author, 2026-10-13)

- Data per dataset: one table of K published studies (`estimate`, `std_error`), K a few thousand.
- Generator: latent study with true effect θ ~ G, independent of its standard error s; reported
  y ~ N(θ, s²); published with probability p(t), t = y/s.
- Target: the mean of G (all studies run, published or not). Truth: analytic mean of the planted G.
- Hidden: the form of G and the form of p. No replication pairs in the data.
- Source research: `reports/Statistics task ideas agents fail.md` §1 and the ranking paragraph;
  `research_notes/Statistics task ideas agents fail/inference_measurement_selection.md`
  (Candidate 1, Ranking and kill tests). All their numbers are K = 2,000, 9 replicates, one range
  of s: hypotheses, not results.

## 1. Identification: Andrews & Kasy, Theorem 3, re-read (2026-10-13)

Source read: NBER working paper w23298 (text extracted from the PDF), §3.2.

**Definition 3 (meta-study data generating process).** Latent variables
(σ\*_i, Θ\*_i, X\*_i, D_i) are jointly i.i.d. across i with
- Θ\*_i ~ μ, **Θ\*_i independent of σ\*_i**;
- X\*_i | Θ\*_i, σ\*_i ~ N(Θ\*_i, σ\*_i²);
- D_i | X\*_i, Θ\*_i, σ\*_i ~ Ber(p(X\*_i / σ\*_i)).
The published studies are the latent studies with D_i = 1; i.i.d. draws (X_j, σ_j) are observed.

**Theorem 3.** In the setup of Definition 3, *suppose that the support of σ contains an open
interval. Then p(·) is identified up to scale, and μ is identified as well.*

What the theorem does and does not say (differences from the research summary):
- Its conditions are exactly: i.i.d. latent studies; normal error with the reported standard
  deviation; Θ\* ⟂ σ\*; publication probability a function of X\*/σ\* only (given X\*/σ\* it does
  not depend on Θ\* or σ\*); support of σ contains an open interval. Nothing else.
- **The lower bound on p is not part of the theorem.** It is our addition, for estimability at
  finite K (a part of G that is almost never published cannot be recovered).
- Paragraph "Dependence on σ" after Corollary 3: with D ~ Ber(p(X\*/σ\*) · q(σ\*)), p is still
  identified; the model is observationally equivalent to Definition 3 with the σ distribution
  reweighted by q. So the research note's "if selection also depended on s the target is not
  identified" is too strong: a *separable* dependence is harmless, a non-separable one is not
  covered. The generator will have none.
- The proof is in the paper's supplement, which was not read; any regularity condition stated only
  there (e.g. on p) is not verified.
- Theorem 1 (replication pairs) identifies p from the asymmetry of the joint density of original
  and replication estimates; the data therefore contain no replications.
- The paper's applications use step functions "with jumps at conventional critical values, and
  possibly at zero" and parametric families for the true effects (gamma for |Θ|, a t
  distribution) (§4 of the paper): the expert default this task hides from.

## 2. Kill test: criteria and design, written BEFORE any run (2026-10-13)

Nothing below is to be changed after results are seen. Operational details the author's brief
left open are fixed here and marked *(operationalisation)*.

### 2.1 Generator

K = 6,000 published rows, 20 replicates per type, latent s log-uniform on [0.05, 0.5] (latent
studies are drawn until K are published). Seeds: `381775000 + 1000·type + replicate`
(replicate 0–19). Truth = analytic mean of G. Every p has min ≥ 0.1 × max (the bound to be
stated in the instruction).

Six types, one form of p each (the report's menu) and four forms of G (no spike-and-slab, which
shows as two columns in a funnel plot):

| Type | G (mean, sd, share below 0) | p(t) |
|---|---|---|
| T1 | shifted gamma, shape 2, right-skewed (0.20, 0.25, 22%) | conventional steps: 0.30, 0.15, 0.35, 1 on t < −1.96, [−1.96, 0), [0, 1.96), ≥ 1.96 |
| T2 | mirrored gamma, shape 2, left-skewed (0.28, 0.30, 16%) | unconventional step: 0.10, 0.40, 1 on t < 0, [0, 1.3), ≥ 1.3 |
| T3 | normal (0.12, 0.22, 29%) | smooth ramp rising past 1.96: 0.1 + 0.9 Φ((t − 2.2)/1.0) |
| T4 | two normals, shouldered not bimodal: 0.7 N(0.10, 0.14²) + 0.3 N(0.55, 0.18²) (0.235, 0.257, 17%) | sign-asymmetric tails: 0.2 + 0.8 Φ((t − 1.8)/0.5) + 0.3 Φ((−t − 2.2)/0.5) |
| T5 | normal (0.30, 0.30, 16%) | in favour of null results: 0.5, 1, 0.35 on t < −1.96, [−1.96, 1.96), ≥ 1.96 |
| T6 | shifted gamma, shape 3 (0.25, 0.28, 18%) | no selection |

Reasoning for the pairing (from the notes' signs only, no new runs): the standard model
over-corrects under a right-skewed G (negative error) and under-corrects under a smooth or oddly
placed p (positive error), so "right skew × odd p" (the notes' cancelling row) is avoided; T2
pairs the odd step with a left skew, whose sign is a guess. T5 is the standard model's own case
(normal G, conventional cuts): the anchor for the precision of a correctly specified fit.
Types whose G and p both differ from the standard model's forms: **T2, T4**.

### 2.2 Methods fitted on every replicate

(i) crude and default: `re_dl` (DerSimonian–Laird random effects); `pet_peese` (conditional,
one-sided 5% test of the PET intercept); `top10` (unweighted mean of the 10% most precise);
`sel3` (normal G, one step at 1.96); `sel4` (normal G, steps at −1.96, 0, 1.96).

(ii) flexible G with conventional cut-offs: `flexG_4` (G free on a θ-grid, cuts −1.96, 0, 1.96);
`flexG_8` (adds ±1.645, ±2.58); `mixG_4` (G a normal mixture with the number of components by
BIC, cuts −1.96, 0, 1.96).

(iii) generic fine sieve, G free on the θ-grid and p piecewise constant on equal cells over
t ∈ [−4, 6] (open cells beyond), log p within the stated bound, penalty λ on squared second
differences of log p. Grid of configurations: cell width {0.25, 0.5, 1.0} × λ {0, 1, 10, 100};
plus first-difference penalties {1, 10} at width 0.5; plus a stronger G penalty at width 0.5,
λ = 10; plus `sieve_cv` (per dataset the (width, λ) with the best 2-fold held-out likelihood).
**The best configuration** = the one with the smallest worst |error| over all 120 fits (chosen
in hindsight, i.e. generous to the sieve).

(iv) truncated likelihood on subsets, with normal G and with grid G: `sigpos_*` (t ≥ 1.96 only);
`sig2_*` (|t| ≥ 1.96, free ratio between the signs); `t4_*` (|t| ≥ 4, free ratio between signs).

(v) the reference `ref`: G = mixture of C normals, p(t) = levels joined by R probit ramps of free
location and width (width down to 0.05, so a step is the limit), levels kept within the stated
bound; forward search over (C, R) from (1, 0), adding a G component or a p term while BIC
improves (C ≤ 4, R ≤ 4); then a check of fitted against observed t within five precision strata
(χ² on t-bins); if that check rejects at 0.001 and structure can still be added, the best next
term is added even though BIC did not ask for it. Runtime per dataset is recorded.

Development and debugging of all estimators use seeds outside the kill-test range (990000+).

### 2.3 Tolerance

Provisional tolerance = (worst |error| of `ref` over all 120 fits) / 0.8.

### 2.4 Kill-or-redesign conditions (the author's four, with operationalisations)

- **C1.** Any method in (i), (ii) or (iv) is within tolerance on all six types.
  *(operationalisation)* For each method: J = number of replicate indices r (of 20) for which it
  is within tolerance on all six types; Π = product over types of its per-type pass fractions.
  C1 is hit if J ≥ 1 or Π ≥ 0.05 for any method.
- **C2.** Worst |error| of the best (iii) configuration ≤ 1.5 × worst |error| of `ref` (over the
  120 fits each).
  *(additional flag, not in the author's list)* J and Π are also reported for every sieve
  configuration. If the best sieve has J ≥ 1 or Π ≥ 0.05 while C2 is nominally not hit, the
  verdict is "marginal": the repo rule (a control without the crux must fail essentially every
  replicate) would not hold, so levers must be tested.
- **C3.** `ref` is biased on any type: |mean error| > 2 × SD/√20.
  *(operationalisation)* With six types a single exceedance between 2 and 3 standard errors
  happens by chance about one time in four. Such a type gets one confirmation run of 20 fresh
  replicates (seeds +500) with the unchanged reference, and the pooled 40 are judged at 2
  standard errors. Above 3 standard errors there is no confirmation run: C3 is hit.
- **C4.** A type is passed by the standard model in any replicate through cancelling
  misspecifications. *(operationalisation)* On the doubly misspecified types (T2, T4), any
  replicate of `sel4` or `sel3` within tolerance is a hit. Passes on singly misspecified types
  are reported, and count only through C1.

### 2.4a Amendments made before the run (development seeds 990000+ only; C1–C4 unchanged)

Written after the estimators were debugged on development data and before any kill-test seed
was generated. Evidence: `dev/task-381775/evidence/prototypes/logs/dev_*.log`.

1. **Numerics.** The normaliser Z(s) is computed on 64–96 nodes in log s and interpolated
   (cubic); relative error 7 × 10⁻⁷ against the exact value (`selftest.py`). Grid-G fits are
   capped at 1,000 L-BFGS iterations (the mean moves by less than 0.0005 between 1,000 and
   10,000, `dev_sieve_convergence.log`); the cross-validation fold fits at 400.
2. **Two more sieve variants in (iii)**, because a strong agent may keep G parsimonious and make
   only p free: `mixcells_w0.5`, `mixcells_w1` (normal-mixture G with components by BIC,
   unpenalised cells of width 0.5 or 1.0 for p, levels within the stated bound). They compete
   for "best (iii) configuration" like the others.
3. **A finding on development data that the criteria must be read with.** On the smooth-ramp
   type the grid sieve is off by +0.10 to +0.15 in every configuration on the one development
   dataset tried, and that is its global optimum (the same point is reached from the truth and
   from the reference's fit; it beats the truth's likelihood by 34–54 with ~110 parameters). It
   fits p ≈ 0.4–0.6 for t < 0 (truth 0.1) and 8% of G below zero (truth 29%): "few negative
   results because few negative effects" is almost as likely as "negative results suppressed".
   So with both functions free the mean is weakly identified at K = 6,000, and the reference
   may be accurate on that type only because its ramp family (probit) is the generator's.
   That would be a fairness defect (a tolerance only a reference sharing the generator's family
   can meet), which C1–C4 do not test. Hence:
4. **Added check F1 (family robustness), run after the main run with the unchanged reference.**
   Type T3 regenerated with two smooth rises that are not probit ramps, 20 replicates each
   (seeds `381775000 + 1000·type + replicate`, types 31 and 32):
   T31 piecewise linear from 0.1 at t = 0.5 to 1 at t = 4.0; T32 asymmetric
   0.1 + 0.9 (1 − exp(−exp((t − 2.6)/0.9))). **F1 is hit** if on either the reference is outside
   the provisional tolerance in more than 1 of 20 replicates, or biased by more than 2 standard
   errors and more than half the tolerance. A hit means "redesign": the idea as specified is
   not fair, whatever C1–C4 say.

### 2.5 Reporting

A table method × type with bias, SD, worst |error| and pass rate at the provisional tolerance;
J and Π per method; the verdict against C1–C4, including results that go against the idea. If
the result is marginal, levers are tested one at a time and each is reported: K; the range of
s; forms of p a coarse grid cannot follow; forms of G that are skewed but show nothing in a
funnel plot. No formatting tricks, unstated conventions or reference-only tolerances.

## 3. Kill test, first run: verdict "redesign" (2026-10-13)

Run: `dev/task-381775/evidence/prototypes/kill_main.jsonl` (seeds as registered),
summary `kill_main_summary.md`, log `logs/kill_main.log`.

**The run was stopped on purpose after 28 of 120 datasets (4 complete replicates, 5 for most
types).** Reason: the reference prototype missed by 0.098 (T1) and 0.082 (T4), so the provisional
tolerance was already 0.098 / 0.8 = 0.123. More replicates can only raise the reference's worst
error, hence the tolerance, and a pass at a tolerance stays a pass at a larger one. The hits
below therefore could not be undone by the remaining 92 datasets.

| Criterion | Result on the completed replicates |
|---|---|
| C1 | **hit**: `sel3` within tolerance on all six types in 4 of 4 replicates, `flexG_8` 4 of 4, `flexG_4` 2 of 4, `sel4` 1 of 4 |
| C2 | **hit**: best sieve worst error 0.099 = 1.01 × the reference's 0.098 |
| C3 | not hit (largest |mean error| 1.6 standard errors), but with n = 4–5 this says little |
| C4 | **hit**: `sel3` and `sel4` within tolerance on T2 and T4 in every replicate |

**Every hit has one cause: the tolerance is 0.12 because of two reference misses, not because
the defaults are good.** Measured errors (bias / SD over 4–5 replicates):

| Method | T1 | T2 | T3 | T4 | T5 | T6 |
|---|---|---|---|---|---|---|
| random effects | +0.147 / 0.004 | +0.132 / 0.005 | +0.178 / 0.001 | +0.141 / 0.005 | −0.097 / 0.006 | −0.004 / 0.005 |
| PET-PEESE | +0.107 / 0.005 | +0.101 / 0.008 | +0.152 / 0.003 | +0.097 / 0.006 | −0.085 / 0.006 | −0.003 / 0.006 |
| top 10% | +0.098 / 0.005 | +0.103 / 0.012 | +0.144 / 0.008 | +0.086 / 0.012 | −0.072 / 0.010 | +0.001 / 0.010 |
| 3-parameter selection | +0.083 / 0.002 | +0.111 / 0.008 | +0.117 / 0.003 | +0.076 / 0.014 | +0.025 / 0.008 | +0.039 / 0.008 |
| 4-step selection | −0.135 / 0.010 | +0.100 / 0.010 | +0.118 / 0.002 | +0.051 / 0.018 | +0.006 / 0.004 | −0.019 / 0.012 |
| flexible G, 4 conventional cells | 0.000 / 0.012 | +0.070 / 0.018 | +0.122 / 0.006 | +0.076 / 0.015 | +0.010 / 0.006 | −0.006 / 0.004 |
| flexible G, 8 conventional cells | −0.004 / 0.020 | +0.056 / 0.024 | +0.101 / 0.010 | +0.053 / 0.011 | +0.008 / 0.006 | −0.011 / 0.007 |
| sieve chosen by cross-validation | +0.023 / 0.028 | +0.020 / 0.029 | +0.031 / 0.038 | +0.009 / 0.038 | +0.007 / 0.028 | −0.034 / 0.087 |
| reference prototype | +0.012 / 0.059 | −0.007 / 0.012 | −0.002 / 0.008 | −0.028 / 0.048 | +0.003 / 0.010 | −0.004 / 0.005 |

Findings:
- The research's signs and sizes hold at K = 6,000: simple correctors +0.09 to +0.18 with
  selection; the standard model −0.135 under a right-skewed G and +0.10 to +0.12 under an odd
  step or a smooth ramp; flexible G with conventional cells still +0.05 to +0.12 on T2–T4.
- On T2, T3, T5, T6 the reference has SD 0.005–0.012, three to five times smaller than the
  sieve's 0.03–0.09. The wedge is wider than the research guessed (1.5–2.5×).
- The truncated subsets are not an escape: significant-only fits miss by 0.1–1.4 on at least two
  types, |t| > 4 fits by 0.1–0.5.
- The grid sieve's +0.10 on one development dataset of T3 was noise in a wide distribution
  (+0.031 / 0.038 here), not a steady bias.
- **Reference failure 1 (search).** The greedy path took a wide ramp first on T1 replicate 2 and
  ended at (C, R) = (2, 4) with +0.098; the BIC-best structure over the whole lattice is (3, 2)
  with −0.034 (`logs/diag_ref_T1_rep2.log`).
- **Reference failure 2 (weak features in sparse regions).** T1's third step (0.30 against 0.15
  below t = −1.96) and T4's left-tail rise live where few studies are published. BIC drops them,
  and the mean then moves by −0.03 (T1) and −0.03 to −0.08 (T4). On T4 even the true structure
  is off by ±0.04 on single datasets (`logs/diag_ref_T4_rep*.log`): **the type itself is weakly
  identified.** A hidden type with such a feature forces a wide tolerance for everybody.
- **A degenerate fit.** With unordered ramps p could go negative between data points, which
  shrinks the normaliser and sends the likelihood to +2,000. Any estimator of this family needs
  p kept positive; the stated bound on p does it.
- A wide smooth rise in p acts like an exponential tilt, which a shift of G's mean can imitate
  (for a normal G, tilting by exp(ct) moves the mean by c (τ²/s + s), nearly constant over most
  of the range of s). This is why sieves are noisy here and why a spurious wide ramp is the
  typical wrong fit.

**Decision (author, 2026-10-13): build the task and harden it,** using this run as the first
calibration evidence. The redesign has two parts: a reference that searches every structure, and
hidden types whose features are all strongly identified.

## 4. Redesign after the first run (2026-10-13)

- **Reference v2 = `tasks/task-381775/solution/estimate.py`.** Every structure (C, R) with
  C ≤ 4, R ≤ 3 is fitted from both of its simpler neighbours (a component split, or a ramp
  inserted at ten locations × two widths × two directions), and the smallest BIC over the whole
  lattice wins; the search stops when a whole diagonal C + R brings no improvement. p is kept
  within the stated bound by a smooth penalty (a hard wall made L-BFGS stop early). The
  precision-strata check is computed and logged, and no longer forces terms: in the first run it
  forced three terms on two datasets without ever being satisfied. Pruning by the parents' BIC was
  tried and removed (it cut the path to the best structure on T1 replicate 2).
  On T1 replicate 2 it now selects (3, 2): −0.034 instead of +0.098.
- **Candidate types, second round** (`sp_core.TYPES2`, seeds 500000 + 1000·type + replicate):
  T1 with two steps instead of three; T4 with the right ramp only; a skewed G with the wide ramp
  (the confounded corner); the old T4 kept for comparison.

## 5. Second and third rounds: which hidden types are fair (2026-10-13)

Reference v2 only, 6 replicates per type (`prototypes/ref2_types2.jsonl`, `ref2_f1_types.jsonl`,
`ref2_round3_K12000.jsonl`; summaries in `prototypes/logs/*_summary.log`). Bias / SD / worst:

| Type (G × p) | K | Reference | Kept? |
|---|---|---|---|
| right-skewed gamma × steps at 0 and 1.96 | 6,000 | +0.001 / 0.010 / 0.017 | yes |
| normal × wide ramp (centre 2.2, width 1.0) | 6,000 / 12,000 | −0.003 / 0.014 / 0.020; −0.001 / 0.007 / 0.011 | yes |
| shouldered mixture × ramp (centre 1.8, width 0.5) | 6,000 | −0.002 / 0.016 / 0.029 | (replaced by the next) |
| shouldered mixture × ramp (centre 1.6, width 0.7, base 0.1) | 12,000 | 0.000 / 0.008 / 0.013 | yes |
| normal × sign step at 0 plus a ramp (centre 2.0, width 0.6) | 12,000 | 0.000 / 0.009 / 0.010 | yes |
| normal × in favour of null results, cuts ±1.96 or ±1.5 | 6,000 | +0.002 / 0.006 / 0.009; +0.007 / 0.010 / 0.017 | yes |
| right-skewed gamma (shape 3) × no selection | 6,000 | −0.003 / 0.004 / 0.008 | yes |
| left-skewed gamma × one step at 2.8 | 6,000 | +0.005 / 0.008 / 0.015 | yes |
| left-skewed gamma (shape 2 or 4) × steps at 0 and 1.3 | 6,000 / 12,000 | −0.010 / 0.015 / 0.034; −0.010 / 0.016 / 0.029; −0.009 / 0.026 / 0.036 | **no** |
| right-skewed gamma × wide ramp | 6,000 | +0.021 / 0.021 / 0.058 | **no** |
| heavy-tailed mixture × wide ramp | 12,000 | +0.004 / 0.022 / 0.047 | **no** |
| shouldered mixture × two-sided tails (first run's T4) | 6,000 | −0.028 / 0.023 / 0.046 | **no** |

Rules read off the table:
- A non-normal G together with a wide ramp is the confounded corner (the tilt of p trades against
  the shape of G): unfair for everybody, so wide ramps go with a normal G, and narrower ramps
  (width ≤ 0.7) with the shouldered mixture.
- A long left tail of G under strong suppression of negative results is weakly identified (the
  tail is seen through one tenth of its studies): no left-skewed G with p(t < 0) = 0.1.
- The reference picked the same structure in 6 of 6 replicates on every kept type.

**F1 (family robustness), on the wide-ramp type at K = 6,000, reference unchanged:** piecewise
linear rise −0.008 / 0.015 / 0.028; asymmetric (complementary log-log) rise +0.014 / 0.019 /
0.047 (one replicate at +0.047, the others within 0.02). So the reference does not need the
generator's ramp family; a strongly asymmetric rise costs some accuracy. The hidden ramps stay
normal-CDF ramps, and a smooth rise of another family is not ruled out by anything the reference
does.

**What the competing routes do** (`prototypes/logs/cmp_K12000_partial.log`, K = 12,000, 1–2
replicates per type, stopped early; and `logs/dev_variants_K6000.log`):
- Standard model (`sel4`): −0.19 to −0.21 (skewed G, conventional steps), +0.10 to +0.13 (odd
  step, wide ramp, high step), +0.05 (narrower ramp), −0.05 (null-favouring, odd cuts).
- Flexible G with 8 conventional cells: fine on conventional steps and no selection; +0.085
  (odd step), +0.10 to +0.11 (wide ramp), +0.05 (narrower ramp), +0.04 (step at 2.8), −0.03
  (null-favouring at ±1.5).
- **Step functions with data-chosen cut points and BIC** (the reference without ramps): +0.025
  and +0.049 on the wide ramp, exact on step types. An agent whose flexible family is "steps at
  estimated thresholds", the field's canonical form, fails the ramp types and its own
  step-function simulator confirms it.
- **Fine sieve** (cells of 0.25, light penalty): within 0.035 on every dataset tried at
  K = 12,000 (+0.019, −0.024, +0.015, +0.019, +0.033, −0.024, +0.033, +0.003, −0.030); coarser
  cells or the cross-validated choice reach +0.05 to +0.08 on the ramp types. **This is the
  route that can still pass by luck** (2–3 times the reference's error, not more). Levers under
  test: the range of standard errors, and ramp types.

**Runtime.** In the verifier image (2 CPUs) the first full-lattice version took 146 s and
1,044 s on two K = 12,000 datasets while the host was overloaded: BLAS started one thread per
host core inside a 2-CPU quota. Fixes: one BLAS thread per process (set in `estimate.py` before
numpy is imported), the structures of one diagonal fitted in two forked processes, ramp starts
screened on every third study, candidate fits capped at 400 iterations with a final polish.
Same structures and the same estimates to four decimals on the five first-run T1 datasets; in
the image, quiet machine: **8 s and 64 s** for the same two datasets (limit 600 s).

## 6. Lever: the range of standard errors (2026-10-13)

`prototypes/lever_s_010_050.jsonl`, table in `logs/lever_s_010_050_table.log`. K = 12,000,
latent standard errors log-uniform on **[0.10, 0.5]** instead of [0.05, 0.5], 4 replicates,
errors per replicate:

| Method | skewed G × steps 0, 1.96 | normal × wide ramp | skewed G × none | shouldered × ramp | normal × step + ramp |
|---|---|---|---|---|---|
| reference | −0.011 −0.015 −0.007 −0.005 | +0.006 −0.014 +0.011 −0.003 | −0.002 −0.002 −0.001 +0.002 | +0.035 +0.001 +0.005 −0.020 | +0.004 −0.020 −0.007 +0.010 |
| fine sieve (cells 0.25) | +0.006 +0.021 +0.129 +0.057 | +0.041 +0.072 +0.069 +0.034 | +0.012 −0.030 +0.004 +0.029 | +0.133 +0.053 +0.133 +0.125 | +0.069 +0.114 −0.005 +0.034 |
| sieve chosen by cross-validation | +0.010 +0.021 +0.080 +0.036 | +0.041 +0.130 +0.069 +0.034 | −0.027 −0.004 +0.003 +0.019 | +0.133 +0.053 +0.133 +0.125 | +0.100 +0.065 +0.031 +0.034 |
| flexible G, 8 conventional cells | −0.002 −0.011 +0.004 +0.017 | +0.154 +0.151 +0.151 +0.137 | −0.022 +0.008 0.000 +0.018 | +0.159 +0.148 +0.155 +0.148 | +0.040 +0.042 +0.033 +0.065 |

**This is the lever that separates the sieve from the reference.** Without the most precise
studies (s below 0.1, i.e. below about 0.4 of the SD of G), a free p and a free G can exchange
a tilt of p for a shift of G almost exactly, and every sieve configuration lands +0.03 to +0.13
too high on at least half the datasets of four types. The reference loses little (worst 0.035 in
20 fits) because its plateaus-and-ramps form cannot tilt. Conventional cells get worse too
(+0.15 on both ramp types).

The range [0.10, 0.5] is also the more realistic one: in standardised units a standard error of
0.1 is a study of about 400 participants and 0.5 one of about 16.

Before adopting it: the reference and the fairness check F1 are being re-run at this range with
8 replicates (`prototypes/ref2_round4_s010.jsonl`), together with the three development forms.

## 7. Final design and reference calibration (2026-10-13)

**Adopted after round 4** (`prototypes/ref2_round4_s010.jsonl`, 8 replicates, K = 12,000,
standard errors on [0.10, 0.5]): reference bias / SD / worst on the candidate types −0.008 /
0.011 / 0.019 (skewed G × steps), −0.004 / 0.008 / 0.015 (wide ramp), −0.001 / 0.006 / 0.010
(null-favouring), −0.004 / 0.014 / 0.025 (shouldered × ramp), −0.012 / 0.014 / 0.030 (step +
ramp), −0.001 / 0.003 / 0.004 (no selection); the three development forms within 0.021; F1 at
this range: piecewise linear −0.005 / 0.011 / 0.022, asymmetric +0.016 / 0.018 / 0.044.

**Data** (`dev/task-381775/provenance/generate_data.py`, seeds 381775101–103 and 381775201–206):

| Set | K | G (mean) | p(t) |
|---|---|---|---|
| literature_1 (dev) | 11,000 | right-skewed gamma, shape 2.5 (0.22) | steps: 0.12, 0.45, 1 on t < 0, [0, 1.3), ≥ 1.3 |
| literature_2 (dev) | 10,000 | normal (0.18) | ramp 0.15 + 0.85 Φ((t − 1.9)/0.8) |
| literature_3 (dev) | 12,000 | left-skewed gamma, shape 3 (0.30) | step: 0.25 below t = 2.8, 1 above |
| hidden_1 | 12,000 | right-skewed gamma, shape 2 (0.20) | steps: 0.15, 0.40, 1 on t < 0, [0, 1.96), ≥ 1.96 |
| hidden_2 | 11,000 | normal, sd 0.22 (0.12) | ramp 0.10 + 0.90 Φ((t − 2.2)/1.0) |
| hidden_3 | 10,000 | shouldered mixture 0.7 N(0.10, 0.14²) + 0.3 N(0.55, 0.18²) (0.235) | in favour of null results: 0.50, 1, 0.35 on t < −1.5, [−1.5, 1.5), ≥ 1.5 |
| hidden_4 | 12,000 | normal, sd 0.25 (0.25) | 0.12 below t = 0; from 0.35 at t = 0 rising to 1 by a ramp centred 2.0, width 0.6 |
| hidden_5 | 10,500 | normal, sd 0.30 (0.30) | ramp 0.10 + 0.90 Φ((t − 1.6)/0.7) |
| hidden_6 | 11,500 | right-skewed gamma, shape 3 (0.16) | no selection |

Standard errors log-uniform on [0.10, 0.5] among all studies run, in every set.

**Reference calibration** (`dev/task-381775/evidence/calibration_runs.jsonl`, 20 fresh replicates
of each hidden parameter set, seeds 9,000,000 + 1000·index + replicate):

| | hidden_1 | hidden_2 | hidden_3 | hidden_4 | hidden_5 | hidden_6 |
|---|---|---|---|---|---|---|
| mean error | −0.007 | 0.000 | +0.006 | 0.000 | −0.003 | 0.000 |
| SD | 0.012 | 0.012 | 0.007 | 0.013 | 0.014 | 0.004 |
| worst | 0.035 | 0.028 | 0.019 | 0.029 | 0.024 | 0.007 |

- Worst of the 120 fits: 0.0349 (hidden_1, replicate 11). All six sets within tolerance in the
  same replicate: 20 of 20.
- **Tolerance rule: the smallest multiple of 0.005 that is at least 1.25 × the reference's worst
  absolute error: 1.25 × 0.0349 = 0.0436 → `TOL_MEAN = 0.045`.**
- **The reference is slightly biased on two sets:** −0.007 on hidden_1 (2.9 standard errors) and
  +0.006 on hidden_3 (3.8 standard errors). By the first kill test's rule C3 that is a hit. The
  sizes are one sixth and one eighth of the tolerance. Likely source on hidden_1: a gamma G
  approximated by a normal mixture. Not fixed; reported in the README.
- First version of the hidden sets (kept in `calibration_runs_design1.jsonl`): the shouldered
  mixture was paired with the centre-1.6 ramp and the normal with the null-favouring steps. The
  mixture × ramp set had SD 0.022 and worst 0.047, which alone would have set the tolerance at
  0.060; the pairing was swapped (a non-normal G with a ramp is the weakly identified corner of
  §5), and only those two sets were re-calibrated.
- Reference runtime in calibration (one process of three on the laptop): median 27 s, maximum
  115 s per dataset.

## 8. Blind trial 1 (low effort) nearly passed; the standard-error law is now hidden (2026-10-13)

**Design 2** = §7 with standard errors log-uniform on [0.10, 0.5] in every literature, brief
`dev/task-381775/evidence/blind_trials/brief_v1.md` (tolerance 0.045 stated).

**Trial quick_v1** (Claude Opus 5.5, effort low, 58 min, 19 tool calls; program and grades in
`blind_trials/quick_v1/`). Real verifier: **reward 0 by 0.001**. Errors on hidden 1–6:
−0.021, +0.015, +0.009, −0.014, **+0.046**, +0.013. One more attempt could pass: the task was
too easy.

What it did:
- It did not take a default. Its simulator had four non-normal G shapes and four p shapes.
- It found that the likelihood of y given s is weakly identified with G on a grid and p on
  cells (+0.05 to +0.27 on its own simulations, always positive), the same thing our trap
  calibration shows.
- **It then looked for extra information and found it in the generator.** A fit of the implied
  density of s among all studies gave nearly the same curve in the three development files,
  close to 1/s. It fixed that law and used the joint likelihood of (y, s): with the law of s
  known, the number of published studies at each s identifies Z(s), hence p.
- Its p is a step function on cells of 0.25 with a total-variation penalty, cells merged where
  log p differs by less than 0.05, then an unpenalised refit: a structure search for p.

**Diagnosis (HARDENING_PRINCIPLES checklist, points 1–3).** The law of s was a fully regular
structure that the instruction did not need: Theorem 3 restricts the distribution of σ only by
its support. Leaving it clean gave an exact extra identity.

**Fix: the law of s is hidden and differs between literatures.** Each dataset draws log s from
its own mixture on [0.1, 0.5]: a uniform part (weight 0.25–0.50) plus one or two truncated-normal
clusters (study sizes cluster in practice). The brief and the facts checklist now say that the
distribution of standard errors is continuous on the range, is not given and differs between
literatures. The reference conditions on s, so it uses nothing of this law.

**Tested cheaply first, with the agent's own program** (`evidence/trial_regrade.py`, fresh
seeds, `blind_trials/quick_v1/regrade_slaw.jsonl`), errors on three replicates per set:

| Set | quick_v1 program | Reference |
|---|---|---|
| hidden_1 | +0.183 +0.174 +0.164 | −0.014 −0.006 −0.012 |
| hidden_2 | +0.060 +0.064 +0.059 | +0.021 −0.007 −0.002 |
| hidden_3 | +0.025 +0.077 +0.082 | −0.009 +0.009 +0.004 |
| hidden_4 | −0.007 +0.001 +0.001 | −0.020 −0.011 +0.011 |
| hidden_5 | +0.193 +0.202 +0.199 | −0.015 +0.010 +0.035 |
| hidden_6 | −0.077 −0.028 −0.049 | −0.006 +0.006 −0.001 |

**Design 3 adopted.** Data regenerated (same seeds, same G and p), reference calibration
restarted (old rows kept in `calibration_runs_design2_loguniform.jsonl`, the unfinished trap and
variant rows of design 2 likewise). Trials quick_v2 (effort low) and careful_v2 (effort high)
started on brief_v2.

Trap calibration of design 2 before it was stopped (2 replicates per set, tolerance 0.045,
`calibration_traps_design2_loguniform.jsonl`): every trap failed at least two sets in both
replicates. Largest errors: random effects +0.22, PET-PEESE +0.18, top 10% +0.19, 3-parameter
selection +0.16, standard 4-step selection +0.17 and −0.13, flexible G with 4 or 8 conventional
cells +0.17 / +0.14, cross-validated sieve +0.16, step function with BIC-chosen cut points
+0.09, averages of two defaults +0.19 / +0.15.

## 9. Design 3b calibrated; handover (2026-10-13, 18:25, office PC → personal laptop)

### 9.1 What changed after §8

- **Design 3a** (first choice of per-literature standard-error laws) made the reference miss by
  0.038 on two of 21 calibration fits (`calibration_runs_design3a_partial.jsonl`). On hidden_6
  (no selection, gamma G) "two normal components plus a ramp" beat the right structure by 2.6 in
  BIC (`logs/diag_cal_hidden6_rep2.log`): with few precise studies the skew of G is not resolved.
- **Design 3b (current):** every hidden law of s keeps a cluster of precise studies (centre
  0.12–0.14) next to its other cluster and its uniform part. The development laws were not
  touched, so the running trials saw the final development files. On 36 fresh fits the reference
  chose the right structure every time, by 15–27 in BIC on five sets
  (`prototypes/dev_bma_design3b.jsonl`).
- BIC-weighted averaging over the fitted structures was tried and rejected (same worst error
  0.0275, worse on hidden_6: +0.018 against −0.004). The reference stays a plain smallest-BIC
  choice. `estimate()` now also records the mean of every fitted structure.

### 9.2 Reference calibration, design 3b (final so far)

`dev/task-381775/evidence/calibration_runs.jsonl`: 120 fits, 20 fresh replicates per hidden set.

| | hidden_1 | hidden_2 | hidden_3 | hidden_4 | hidden_5 | hidden_6 |
|---|---|---|---|---|---|---|
| mean error | −0.006 | −0.001 | +0.002 | −0.002 | −0.003 | −0.001 |
| SD | 0.005 | 0.011 | 0.010 | 0.013 | 0.015 | 0.004 |
| worst | 0.014 | 0.020 | 0.020 | 0.029 | 0.029 | 0.009 |

- Worst of the 120 fits: 0.0292 (hidden_5, replicate 0). All six sets within tolerance in the
  same replicate: 20 of 20.
- **Tolerance rule: smallest multiple of 0.005 that is at least 1.25 × the worst error:
  1.25 × 0.0292 = 0.0366 → `TOL_MEAN = 0.040`** (set in `tests/test_state.py`; the facts checklist
  says 0.040; the trial briefs v1 and v2 said 0.045).
- The reference is biased by −0.006 on hidden_1 (5.5 standard errors; a gamma G fitted by a
  normal mixture). Small against the tolerance, real, and to be stated in the README.
- Runtime in calibration (2 processes, laptop shared with two trials): median 50 s, max 152 s.

### 9.3 State of every piece at handover

| Piece | State |
|---|---|
| `tasks/task-381775/` data | final design 3b: 3 development and 6 hidden sets installed; `tests/generate_data.py` shipped |
| `solution/estimate.py` | final so far; reward 1 in the real verifier on design 2 (13/13, 393 s). **Not yet re-graded on design 3b.** |
| `tests/test_state.py`, `test.sh`, Dockerfiles, `task.toml` | done; `TOL_MEAN = 0.040` |
| `tasks/task-381775/README.md` | Difficulty and Reference solution drafted **with design-2 numbers**; `RUNTIME_SENTENCE` and `VERIFICATION_SECTION` are placeholders. Layer 3 must mention that the law of s is hidden. |
| `instruction.md` | **not written (the author writes it)** from `docs/task-381775/instruction-facts-checklist.md`, which is current |
| reference calibration | **done** (§9.2) |
| trap calibration | **to redo on design 3b** (design-2 rows kept as `calibration_traps_design2_loguniform.jsonl`) |
| positive variants `ref_lite`, `ref_hq`, `grid_g` | **never calibrated**: unknown whether each passes. `steps_bic` is a negative control. |
| controls in the real verifier | only `oracle` and `nop`, on design 2. All 27 to run. |
| Harbor oracle ×5, nop, offline build, byte-for-byte regeneration (`regen.sh`) | **not done** |
| `solution/evidence/`, `ship_evidence.py`, `runs.md`, `calibration_table.md` | **not done** |
| blind trials on design 3 | **unfinished**, see §9.4 |

### 9.4 Blind trials on design 3 (brief_v2): unfinished

Both agents (Opus 5.5, effort low and effort high) were started at 16:45 on the final
development files and were still validating at 18:25 when the session had to end. Their programs
as they stood at 18:15 are saved as `blind_trials/quick_v2/estimate.py` and
`blind_trials/careful_v2/estimate.py`. **These are interim programs, not finished trials.** An
interim grading against the real verifier was started; if `evidence/logs/grade_*_interim.log`
is empty, it did not finish. The sandboxes (`C:/Users/abdul/selpub_trials/`, with the isolated
venv) are on the office PC only.

### 9.5 Next steps, in order

1. Re-create the trial environment on the new machine: a venv with numpy 1.26.4, scipy 1.13.1,
   pandas 2.2.2, numba 0.60.0 outside the repo; sandboxes `quick_v3`, `careful_v3` with
   `blind_trials/brief_v2.md` (change 0.045 to 0.040), `data/` from
   `tasks/task-381775/environment/data`, an empty `estimator/`; prompt in
   `blind_trials/trial_prompt.md`. Fix the paths in `evidence/controls.sh`, `harbor.sh`,
   `trial_regrade.py` (`TRIAL_PY`) and `grade_trial.sh` usage for that machine.
2. Build the verifier image (`docker build -t selpub-verifier:local tasks/task-381775/tests`) and
   check the reference on design 3b: `bash evidence/controls.sh oracle nop`.
3. Grade the two interim programs with `grade_trial.sh` and run them through
   `trial_regrade.py` (fresh replicates). If either passes or comes close, read it, find its
   rigid assumption and harden (HARDENING_PRINCIPLES checklist) before anything else.
4. Run fresh blind trials (low and high effort) to completion; both must fail with margin.
5. Calibrate the traps (4 replicates) and the positive variants (6 replicates):
   `CAL_EST=... CAL_OUT=calibration_traps.jsonl python calibrate.py 0 4`, and
   `CAL_EST=ref_lite,ref_hq,grid_g CAL_OUT=calibration_variants.jsonl python calibrate.py 0 6`.
   A positive variant that fails is removed or reclassified; a trap that passes all six sets in
   any replicate means the science must be strengthened.
6. All controls in the real verifier (`controls.sh`), Harbor oracle ×5 and nop (`harbor.sh` with
   the brief as instruction), `regen.sh`.
7. README Verification (tolerance rule with the numbers of §9.2, trap table, controls table,
   trials, runs), `ship_evidence.py`, `tools/make_upload.py 381775` after the author has written
   `instruction.md`.
8. Go through `docs/REVIEW_CHECKS.md` item by item.

Lever kept in reserve if a careful trial passes: more hidden sets with a smooth rise of p
(step-function families land 0.04–0.15 off there); the criterion used for structure selection
(with a skewed G, held-out likelihood or AIC prefers a spurious wide ramp that is about 0.10
off, §3); never formatting tricks or a tolerance only the reference can meet.

### 9.6 Interim grade of quick_v2, partial (2026-10-13, 18:35)

The low-effort agent's program as it stood at 18:15 (not its final version; the trial was still
running), in the real verifier image on the final hidden data. The machine was overloaded and
only the first sets finished before the session ended
(`blind_trials/quick_v2/grades_interim_partial.jsonl`):

| Set | Estimate | Truth | Error | Seconds |
|---|---|---|---|---|
| hidden_1 | 0.411 | 0.200 | +0.211 | 353 |
| hidden_2 | 0.157 | 0.120 | +0.037 | 333 |
| hidden_3 | 0.159 | 0.235 | −0.076 | 243 |

Two sets are outside the tolerance of 0.040 by a wide margin, so this program scores reward 0
whatever the other three give. The run times are inflated by the load (two trial agents and a
calibration on a 4-core machine); they say nothing about the 600 s limit. The careful agent's
interim program was not graded. Both trials still have to be run to completion (§9.5 steps 3–4).

## 10. Personal laptop: setup, reference check, interim programs graded (2026-10-13)

### 10.1 Machine

Intel i5-7200U (2 cores, 4 threads), 8 GB. WSL capped at 3 GB; `processors` raised from 2 to 4
in `.wslconfig` (author's permission) so the 2-CPU verifier container no longer shares its CPUs
with the Docker daemon. Windows upgraded WSL (to 3.0.3) in the background during the first run and
cut the per-dataset timing pass short; Docker Desktop was restarted. Repo at
`C:/Users/abdul/OneDrive/Desktop/Turing-tasks` (paths in `controls.sh`, `harbor.sh` fixed);
trial venv and sandboxes in `C:/Users/abdul/selpub_trials/` (same path as on the office PC, so
`trial_regrade.py` and the trial prompt are unchanged). Empty `environment/data/site_1..3`
directories left over from the old task were deleted (git does not track empty directories; the
Dockerfile `COPY` would have shipped them). `grade_trial.sh` gained `SETS`, `OUT_NAME`,
`NO_VERIFIER`; `trial_regrade.py` gained `REGRADE_PROCS`.

### 10.2 Reference on the final data (design 3b), real verifier, quiet machine

`controls.sh oracle nop` (`logs/controls_oracle_nop_laptop.log`): **oracle reward 1, 13/13,
429.5 s in total; nop reward 0.** Per dataset (separate pass, same image, 2 CPUs):

| Set | hidden_1 | hidden_2 | hidden_3 | hidden_4 | hidden_5 | hidden_6 |
|---|---|---|---|---|---|---|
| seconds | 149 | 16 | 66 | 49 | 12 | 47 |
| error | −0.009 | +0.015 | +0.003 | +0.003 | −0.015 | −0.001 |

### 10.3 Interim trial programs of §9.4 (saved at 18:15 on the office PC; not finished trials)

Real verifier image, quiet machine (`logs/grade_interim_v2_laptop.log`):

| Program | hidden_1 | hidden_2 | hidden_3 | hidden_4 | hidden_5 | hidden_6 | reward |
|---|---|---|---|---|---|---|---|
| quick_v2 (1–3 from §9.6) | +0.211 | +0.037 | −0.076 | +0.046 | +0.016 | −0.116 | 0 |
| careful_v2 | +0.001 | +0.137 | +0.019 | +0.046 | +0.055 | −0.001 | 0 |

quick_v2 takes 313–353 s per set on a quiet machine (its own cost, not load). careful_v2 (G free
on a θ-grid, p a step function with cut points by binary segmentation and a log-likelihood gain of
6) takes 5–15 s. On fresh replicates (`trial_regrade.py`, seeds 9,500,000 + …, 3 replicates,
`blind_trials/careful_v2/regrade_fresh.jsonl`):

| Set | hidden_1 | hidden_2 | hidden_3 | hidden_4 | hidden_5 | hidden_6 |
|---|---|---|---|---|---|---|
| careful_v2 | −0.023 −0.003 −0.004 | +0.108 +0.186 +0.129 | −0.018 +0.004 −0.017 | +0.032 +0.079 +0.081 | +0.030 +0.050 +0.058 | −0.003 +0.005 −0.002 |

It fails every replicate, always on the wide ramp (hidden_2, 2.7–4.6 × the tolerance): a step
family cannot follow a slow rise, and its own step-function checks cannot see that. Its misses on
hidden_4 (+0.032 to +0.081) and hidden_5 (+0.030 to +0.058) are near the tolerance, so the margin
of the design rests mainly on hidden_2. Not hardened further: the program failed clearly, and it
was not the agent's final version; the fresh trials decide (§9.5 step 4).

## 11. Fresh blind trials v3: the careful agent passes; handover (2026-10-14, laptop → office PC)

### 11.1 Results (brief_v2 with tolerance 0.040, final design 3b data, real verifier image)

Sandboxes `C:/Users/abdul/selpub_trials/{quick_v3,careful_v3}` (laptop); programs, reports and
grades saved in `dev/task-381775/evidence/blind_trials/{quick_v3,careful_v3}/`
(`report.md` = the agent's own report, condensed). Grading log `evidence/logs/grade_trials_v3.log`.

| Trial | Agent | Errors hidden_1 … hidden_6 | Reward |
|---|---|---|---|
| quick_v3 | Opus 5.5 low, 15 min, 14 tool calls | +0.060, **+0.089**, −0.004, −0.035, −0.009, −0.061 | **0** (raw grades; fails 1, 2, 6) |
| careful_v3 | Opus 5.5 high, 8.9 h, 205 tool calls | +0.002, +0.000, +0.000, −0.013, +0.000, −0.001 | **1** (official, 13/13) |

- quick_v3: G on 70 grid points, p on cells 0.25 wide (the fine sieve of §6). Its own simulation
  showed +0.068 on a smooth p and it stopped anyway ("work efficiently"): the early-stop failure.
  The official test.sh pass did not run (the session ended); the raw grades already fail three
  sets. Its hidden_6 run is logged at 2044 s although `timeout 600` wraps it: almost certainly the
  laptop suspended; re-time it on the office PC if it matters.
- careful_v3 runs 388–429 s per set (50 s on hidden_6) on 2 CPUs; the whole official verifier took
  1,877 s (limit 4,200).

### 11.2 Diagnosis: the careful agent rebuilt the reference

`careful_v3/estimator/estimate.py`: conditional likelihood of t given s; G a log-spline density on
a fine grid (32 B-splines, ridge 1e-6) plus point masses for outlying estimates; p = plateaus
joined by up to 5 transitions, each a step, probit, logistic or linear ramp, levels within the
stated floor; forward selection with CUSUM proposals and a likelihood-ratio threshold of 20;
final answer averaged over kind swaps, the profile of a smooth transition's location, and a
"floor exactly at max/10" sub-model with prior odds 5. Its simulator had 13 forms of G and
20 forms of p. Every hidden p (steps, probit ramps) lies inside its family and G is free, so the
hidden forms are hidden but not *outside* what a careful agent builds (HARDENING_PRINCIPLES
point 1). The design as it stands is **not ready**.

Rigid assumptions of the passing program (candidate hidden structures, checklist step 2):
- (a) **Floor prior:** prior odds 5 that the lowest plateau sits exactly at max p / 10, read off
  development literature 1. Its own report: −0.04 to −0.06 when a smooth p has its floor at
  0.2–0.25 and the data are weak. Hidden_2 and hidden_5 have floor exactly 0.10, which suits it.
- (b) **p = plateaus + monotone CDF-shaped transitions**, each kept only at LR ≥ 20: weak
  features are dropped (compare reference failure 2 in §3).
- (c) **G smooth on a grid:** point masses only for outlying estimates, so a spike of exact
  null effects is smoothed (the original design excluded spike-and-slab G because it "shows as two
  columns in a funnel plot": re-check that reason before using it).
- (d) **Time guards** at 300 s / 400 s: it already uses 388–429 s per set.

### 11.3 Next steps, in order (nothing of this started)

1. Test cheaply first (HARDENING_PRINCIPLES checklist step 3): add candidate parameter sets to
   `dev/task-381775/provenance/generate_data.py` SPECS (or a variant module) and run
   `trial_regrade.py blind_trials/careful_v3/estimator/estimate.py <out> 0 3 ref <specs>` with
   `REGRADE_PROCS=2`, so careful_v3 and the reference see the same fresh replicates. Candidates:
   L1 smooth ramp with floor 0.2–0.3 (targets a); L2 spike-and-slab G with 40–60 % exact zeros
   (targets c); L3 a staircase of close thresholds (e.g. 1.645, 1.96, 2.58) with moderate jumps
   (targets b). Keep a lever only if careful_v3 misses by clearly more than 0.040 (a hair counts
   as a pass) while the reference stays well inside; also run quick_v3's program on it.
2. If a lever works: rebuild the hidden sets (and, if needed, one development set so the
   instruction's facts stay true), re-calibrate the reference (120 fits, tolerance rule of §9.2),
   check `instruction-facts-checklist.md` (it must still be true and must not name the forms).
3. Fresh blind trials quick_v4 / careful_v4 (new sandboxes, brief with the current tolerance),
   one at a time with nothing else running; both must fail with a clear margin.
4. Then §9.5 steps 5–8 (traps, positive variants, all controls, Harbor ×5 + nop, regen.sh, README,
   ship_evidence.py, REVIEW_CHECKS).

Machine notes: `controls.sh` and `harbor.sh` now find the repo from their own location (works on
both machines; pass `harbor.sh` an absolute instruction path). `grade_trial.sh` needs
`<trial>/estimator/estimate.py`. The laptop's `.wslconfig` was changed to 4 processors; the
speed gain was never measured. The office PC still has its own sandboxes from §9.4 and the venv
at the same path as `TRIAL_PY`.

## 12. Hardening after careful_v3 (2026-10-14, office PC, Fable 5.1 at extra-high effort)

### 12.1 Setup

Office PC (4 cores). Pulled `ada1d0f`; no leftover `site_*` directories; trial venv at
`C:/Users/abdul/selpub_trials/venv` with the four pinned packages; verifier image rebuilt
(`logs/docker_build_office.log`). `trial_regrade.py` gained `EXTRA_SPECS` (comma list of modules
whose `SPECS` are appended to the generator's, so candidate structures never touch the shipped
`generate_data.py`); candidates live in `evidence/lever_specs.py`, `lever_specs2.py`,
`lever_specs3.py`; `prototypes/diag_lever.py` runs a trial program with `--verbose` on one
replicate and keeps its log.

### 12.2 Why the careful agent passed, before any run

`careful_v3/estimator/estimate.py` is a universal version of the reference: G a log-spline on a
fine grid (32 B-splines, any shape), p plateaus joined by up to five transitions of four kinds
(any step or S-curve, either direction), conditional likelihood given s, forward selection at
likelihood ratio 20. Every hidden form of design 3b (steps, probit ramps, every G, every law of
s) lies inside that family. Hiding more forms of G, p or the law of s therefore cannot give it a
large systematic miss while leaving the reference exact: both see the same information. What
remains is a *statistical* asymmetry: with K ≈ 11,000 a free G and a parsimonious p are only
weakly identified against each other (the tilt confound of §3), so a feature of p that a free G
can absorb is lost, and the parsimony criterion then rejects the feature. A parametric mixture G
(the reference; also the field's practice in Andrews & Kasy's applications) cannot absorb it.
Every blind-trial agent so far (quick v1–v3, careful v2–v3) chose a free G: it is the AI
default once the instruction says "the form of G is not given".

### 12.3 Lever round 1: the three levers of §11.3 and three more (`blind_trials/careful_v3/regrade_levers.jsonl`)

Fresh replicates (seeds 9,500,000 + 1000·index + replicate), careful_v3's program and the
reference on the same data, errors per replicate (tolerance 0.040):

| Candidate (`lever_specs.py`) | careful_v3 | reference | verdict |
|---|---|---|---|
| normal(0.12, 0.22) × ramp 0.30 + 0.70 Φ((t − 2.2)/1.0) | +0.011, **+0.107**, +0.004 | −0.001, +0.009, +0.005 | bites 1 of 3 |
| normal(0.25, 0.25) × ramp 0.25 + 0.75 Φ((t − 1.8)/0.6) | −0.019, +0.020, **−0.054** | −0.012, +0.006, −0.013 | bites 1 of 3 |
| 0.5 δ₀ + 0.5 N(0.40, 0.25²) × steps 0, 1.96 (0.15, 0.40, 1) | −0.008, −0.020, −0.008 | −0.016, −0.032, −0.019 | out: hurts the reference |
| normal(0.20, 0.25) × steps 1.645, 1.96, 2.576 (0.15, 0.35, 0.60, 1) | 0.000, +0.001, +0.005 | −0.003, +0.002, +0.010 | out |
| gamma(2.0; 0.20, 0.25) × steps −1.96, 0, 1.96 (0.30, 0.15, 0.40, 1) | +0.004, +0.006, −0.004 | −0.019, −0.017, −0.028 | out: hurts the reference |
| normal(0.20, 0.25) × 0.15 + 0.85 Φ((t − 1.8)/0.5) − 0.55 Φ((t − 3.5)/0.6) ("bump": a fall for very large t) | **−0.080, −0.077**, −0.022 | +0.005, +0.002, −0.004 | bites 2 of 3, same sign |

Verbose diagnoses (`prototypes/logs/diag_lever_*`):
- Bump, replicate 0: the agent fitted one ramp at 1.86 and stopped, the best further term having
  LR 12.1 < 20; its free G had absorbed the fall at 3.5 (only precise studies reach t > 3.5, so
  there a feature of p is confounded with the right tail of G). Mean 0.120, truth 0.200. The
  reference's lattice has (1, 2) better than (1, 1) by 60.6 BIC points and gets +0.005.
- Ramp with floor 0.30, replicate 1: the agent found **no selection at all** (best term LR 11.8)
  and returned the no-selection mean 0.227, truth 0.120. For the reference's parametric G the
  ramp beats "no selection" by 229–251 BIC points on the same two replicates. The 12-s runtime
  that looked like a crash in the regrade log is this early stop.
- Ramp with floor 0.25, replicate 2: the −0.054 is the agent's prior (odds 5) that the lowest
  plateau sits exactly at max/10, as its own report predicted (−0.04 to −0.06).

So the contrast of a smooth feature is the dial: a factor-10 ramp (hidden_2, hidden_5) is found
every time; a factor-3 ramp is lost about one time in three; a smooth fall in the far right
tail is lost two times in three. Round 2 (`lever_specs2.py`: location and depth of the fall, a
second rise instead of a fall, G shapes) and round 3 (`lever_specs3.py`: floors 0.25 / 0.35 /
0.45, widths 0.7 / 1.2, skewed and shouldered G) run on 3 replicates each
(`regrade_levers23.jsonl`).

### 12.4 Structural candidate tested and dropped: size classes

Prototype `prototypes/class_proto.py`: three size classes with their own ranges of s and their
own G (small studies with larger effects, the classical small-study effect), one shared p,
target the mean over all studies run (class shares recovered by Σ 1/Z_c(s_i)). Measured on two
fresh literatures: the pooled reference (ignoring the class) −0.013 / +0.027; stratified means
weighted by the *published* class shares −0.009 / −0.011; the Horvitz–Thompson identity holds to
0.001. The misses are small because the larger effects of small studies raise their publication
rate, so the class shares barely distort. Not pursued (`prototypes/class_proto.jsonl`).

### 12.5 Lever rounds 2 and 3 (`blind_trials/careful_v3/regrade_levers23.jsonl`, 3 replicates each)

Errors of careful_v3's program / the reference. Normal G N(0.20, 0.25²) unless stated; ramps of
round 3 are floor + (1 − floor) Φ((t − 2.0)/width) with G N(0.15, 0.25²); the "fall" is the
bump of §12.3 with the fall's centre moved.

| Candidate | careful_v3 | reference | verdict |
|---|---|---|---|
| fall centred 3.0 | +0.021, −0.071, +0.022 | +0.002, −0.011, +0.006 | 1 of 3 |
| fall centred 4.0 | +0.055, −0.061, −0.058 | +0.011, −0.023, −0.000 | 3 of 3, but reference to 0.023 |
| fall to 0.25 instead of 0.45 | −0.001, −0.073, +0.007 | +0.016, −0.026, −0.007 | 1 of 3 |
| fall, G sd 0.35 | +0.018, +0.041, +0.093 | +0.012, +0.023, −0.002 | 2 of 3, erratic |
| fall, gamma G | −0.089, −0.072, −0.072 | **−0.106, −0.101, −0.047** | out: confounded for everyone |
| second rise at 3.5, smooth (0.12, 0.50, 1) | +0.056, +0.021, −0.016 | +0.008, +0.020, +0.007 | 1 of 3 |
| second rise at 3.5, step | +0.009, −0.010, −0.005 | +0.005, −0.006, −0.006 | none: steps are visible |
| ramp floor 0.25, width 0.7 | −0.051, +0.009, −0.054 | −0.014, −0.001, −0.010 | 2 of 3 |
| ramp floor 0.25, width 1.2 | −0.075, +0.155, +0.013 | −0.005, +0.008, −0.007 | 2 of 3 |
| ramp floor 0.35, width 0.7 | −0.012, +0.017, +0.025 | +0.013, 0.000, −0.007 | none |
| **ramp floor 0.35, width 1.2** | **+0.100, +0.107, +0.085** | +0.011, −0.001, +0.016 | **3 of 3** |
| **ramp floor 0.45, width 0.7** | **+0.098, +0.060, +0.087** | −0.000, +0.003, −0.011 | **3 of 3** |
| ramp floor 0.45, width 1.2 | +0.077, +0.078, +0.080 | **+0.077**, +0.014, +0.016 | out: beyond identifiability |
| ramp floor 0.35, width 1.0, gamma G | −0.043, +0.121, +0.127 | +0.021, **+0.072**, −0.001 | out |
| ramp floor 0.35, width 1.0, shouldered G | +0.100, +0.131, +0.135 | +0.033, **−0.048**, −0.017 | out |

Reading: (i) the free-G agent loses a smooth ramp whenever the ramp is wide *and* its contrast is
moderate (floor 0.35 with width 1.2) or its contrast is low (floor 0.45 with width 0.7); each
time it reports the no-selection mean, +0.06 to +0.11; (ii) it loses a smooth fall in the far
tail two times in three (−0.06 to −0.08); (iii) every smooth feature must go with a normal G,
since with a skewed or shouldered G the reference is confounded too (the rule of §5, confirmed);
(iv) the edge of identifiability for the reference is floor 0.45 with a wide ramp.

### 12.6 Confirmation of a first draft, and what it changed (`regrade_v4draft.jsonl`)

First draft (`lever_specs4.py`): hidden_2 → ramp 0.35/1.2, hidden_5 → far-tail fall, hidden_6 →
ramp 0.45/0.7, each with the old set's law of s; hidden_1, 3, 4 kept. Fresh replicates:

| Draft set | careful_v3 | reference | quick_v3 (sieve, 2 reps) |
|---|---|---|---|
| hidden_1 (unchanged) | +0.008, +0.012, −0.003 | −0.002, +0.005, −0.006 | +0.002, −0.002 |
| ramp 0.35/1.2, G N(0.12, 0.22²) | +0.009, **+0.091, +0.051** | +0.009, +0.008, −0.005 | −0.024, +0.011 |
| hidden_3 (unchanged) | +0.002, −0.015, +0.016 | +0.003, −0.015, +0.019 | −0.008, −0.017 |
| hidden_4 (unchanged) | −0.006, −0.020, −0.012 | −0.006, −0.011, −0.012 | **+0.045**, +0.006 |
| fall at 3.5, G N(0.18, 0.25²) | +0.009, −0.033, **−0.065** | +0.032, +0.003, −0.000 | +0.016, +0.011 |
| ramp 0.45/0.7, G N(0.22, 0.25²) | −0.032, +0.023, **+0.052** | −0.002, −0.000, +0.014 | +0.004, **+0.064** |

Two lessons. (i) The bite on the free-G agent was weaker than in the sweep (2/3, 1/3, 1/3
instead of 3/3, 2/3, 3/3): the drafts used hidden_6's law of s, which has a tight cluster of very
precise studies (35 % at s ≈ 0.12), and precise studies let a free G see the ramp; the sweep used
hidden_2's law (70 % around 0.14 with spread 0.20). The biting sets therefore get hidden_2-like
laws of s. (ii) **The sieve (quick_v3) passes moderate selection**: its free cells follow a mild
ramp, and its errors are then noise of SD ≈ 0.03. It broke on design 3b's hidden_2 (the factor-10
wide ramp, +0.089) and the step-only family broke there too (+0.11 to +0.19, §10.3): strong wide
smooth selection must stay in the design. Note also that quick_v3's +0.060 on the real hidden_1
was partly noise (fresh replicates: +0.002, −0.002).

### 12.7 Design 4 as installed (2026-10-14; `provenance/generate_data.py`, data regenerated)

| Set | K | G (mean) | p(t) | bites |
|---|---|---|---|---|
| literature_1 (dev) | 11,000 | right-skewed gamma, shape 2.5 (0.22) | steps 0.12, 0.45, 1 at 0, 1.3 | — |
| literature_2 (dev) | 10,000 | normal (0.18) | **0.25** + 0.75 Φ((t − 1.9)/0.8) (floor was 0.15) | — |
| literature_3 (dev) | 12,000 | left-skewed gamma, shape 3 (0.30) | step 0.25 → 1 at 2.8 | — |
| hidden_1 | 12,000 | right-skewed gamma, shape 2 (0.20) | steps 0.15, 0.40, 1 at 0, 1.96 | normal-G defaults (−0.13 to −0.21) |
| hidden_2 | 11,000 | normal, sd 0.22 (0.12) | 0.10 + 0.90 Φ((t − 2.2)/1.0) | sieves (+0.09), step families (+0.11 to +0.19), conventional cells (+0.15) |
| hidden_3 | 10,000 | shouldered mixture (0.235) | 0.50, 1, 0.35 at −1.5, 1.5 | monotone-p assumptions, standard model (−0.05) |
| hidden_4 | 12,000 | normal, sd 0.25 (0.15) | **0.35 + 0.65 Φ((t − 2.1)/1.2)** | free-G structure search (+0.05 to +0.11) |
| hidden_5 | 10,500 | normal, sd 0.25 (0.22) | **0.15 + 0.85 Φ((t − 1.8)/0.5) − 0.55 Φ((t − 3.5)/0.6)** | free G absorbs the far-tail fall (−0.06 to −0.08) |
| hidden_6 | 11,500 | normal, sd 0.25 (0.18) | **0.45 + 0.55 Φ((t − 2.0)/0.7)** | free-G structure search (+0.05 to +0.10) |

Laws of s: hidden_4 (0.30 uniform; 0.70 around 0.15, spread 0.22); hidden_5 (0.35; 0.65 around
0.14, spread 0.20); hidden_6 (0.30; 0.60 around 0.14, spread 0.20; 0.10 around 0.35, spread
0.15); the others unchanged from §7–§9. Seeds unchanged. Every p has its minimum at or above one
tenth of its maximum (floors 0.10–0.45 of the maximum; the facts checklist's internal note
updated). The design-3b reference calibration is kept as `calibration_runs_design3b.jsonl`.
### 12.8 Design 4 measured: the two trial programs fail every replicate; two sets need tightening

Fresh replicates of the installed sets (`blind_trials/*/regrade_design4.jsonl`):

| Set | careful_v3 (3 reps) | quick_v3 (2 reps) | reference (same data) |
|---|---|---|---|
| hidden_1 | −0.018, 0.000, −0.004 | −0.039, **−0.041** | −0.026, −0.009, −0.009 |
| hidden_2 | +0.008, +0.014, +0.009 | **+0.066**, −0.007 | +0.021, −0.007, −0.002 |
| hidden_3 | −0.017, +0.005, −0.007 | **−0.045**, +0.005 | −0.014, +0.009, −0.002 |
| hidden_4 | **+0.101, +0.112, +0.112** | +0.013, **+0.105** | −0.009, +0.007, −0.013 |
| hidden_5 | **−0.069**, −0.018, −0.034 | −0.023, −0.010 | −0.001, +0.016, +0.015 |
| hidden_6 | **+0.049**, +0.020, +0.013 | +0.025, −0.032 | −0.003, +0.001, −0.010 |

careful_v3 fails 3 of 3 replicates (hidden_4 alone by 2.5–2.8 × the tolerance; its verbose log
shows the no-selection stop of §12.3). quick_v3 fails 2 of 2, each time on different sets. With
hidden_2's law of s (no tight cluster of very precise studies) the moderate ramp bites every time,
confirming §12.6 (i).

Reference calibration, 20 fresh replicates per set (`calibration_runs.jsonl`,
`logs/calibrate_reference_v4.log`):

| | hidden_1 | hidden_2 | hidden_3 | hidden_4 | hidden_5 | hidden_6 |
|---|---|---|---|---|---|---|
| mean error | −0.006 | −0.001 | +0.002 | −0.006 | +0.004 | +0.002 |
| SD | 0.005 | 0.011 | 0.010 | **0.016** | **0.016** | 0.008 |
| worst | 0.014 | 0.020 | 0.020 | **0.038** | **0.049** | 0.018 |
| median seconds | 74 | 10 | 47 | 10 | 24 | 10 |

The tolerance rule would give 1.25 × 0.049 → 0.065: too loose. hidden_6 (floor 0.45, width 0.7)
is both well identified (SD 0.008) and biting, so the narrower ramp is the better shape; hidden_4's
wide ramp (width 1.2) is the weakly identified one. On hidden_5's worst replicate the reference
chose the right structure (1, 2) and its own maximum-likelihood answer was +0.049 (the (2, 2)
fit, 26 BIC points worse, gave +0.022): the far-tail fall is inherently noisier for the
reference, not a search slip. Candidates (`lever_specs5.py`), reference calibration on 20
replicates then careful_v3 on 3: hidden_4 with width 1.0, or floor 0.40 with width 0.8, or the
same ramp with a slightly more precise law of s; hidden_5 with the fall centred at 3.3, or
deeper (to 0.35), or G sd 0.22.

### 12.9 Candidates measured; final hidden_4 and hidden_5 (`calibration_candidates_h4h5.jsonl`, `regrade_candidates_h4h5.jsonl`)

| Candidate | reference, 20 reps: SD / worst | careful_v3, 3 reps |
|---|---|---|
| **hidden_4: floor 0.35, width 1.0** | 0.010 / 0.019 | **+0.083, +0.103, +0.075** |
| floor 0.40, width 0.8 | 0.009 / 0.021 | +0.003, −0.005, −0.083 |
| floor 0.35, width 1.2, more precise s | 0.025 / **0.101** | +0.101, +0.107, +0.109 |
| **hidden_5: fall centred 3.3** | 0.011 / 0.024 | **−0.069, −0.083**, +0.002 |
| fall to 0.35 (deeper) | 0.011 / 0.017 | −0.016, −0.049, −0.049 (its 400-s guard binds) |
| G sd 0.22 | 0.016 / **0.056** | −0.012, −0.066, +0.002 |

Installed: hidden_4 = normal(0.15, 0.25) × 0.35 + 0.65 Φ((t − 2.1)/1.0); hidden_5 =
normal(0.22, 0.25) × 0.15 + 0.85 Φ((t − 1.8)/0.5) − 0.55 Φ((t − 3.3)/0.6). The reference's worst
over the six sets is now 0.024 (hidden_5), so the tolerance rule gives about 0.030–0.035
(exact value from the official calibration seeds of the two sets, §12.10). The design-4 draft
rows of hidden_4/5 are kept in `calibration_runs_design4_draft_h4h5.jsonl`.

### 12.10 Official calibration of the adjusted sets: hidden_4 holds, the far-tail fall does not

`calibration_runs.jsonl` (official seeds 9,000,000 + 1000·index + replicate), 20 replicates:
hidden_4 (ramp 0.35/1.0) mean −0.004, SD 0.013, worst 0.029; hidden_5 (fall at 3.3) mean +0.006,
SD 0.014, **worst 0.042**. Over 60 fits of three versions of the fall (centre 3.5, centre 3.3 on
candidate seeds, centre 3.3 on official seeds) the reference's worst errors were 0.049, 0.024,
0.042: the parameters of a fall in the sparsely published far tail trade against the mean of G,
and the reference's own maximum-likelihood answer occasionally lands 0.04–0.05 off. The other
five sets have worst 0.029, which supports `TOL_MEAN = 0.040` unchanged (1.25 × 0.029 = 0.036 →
0.040) and leaves the instruction's number as it is. hidden_5 is therefore replaced; candidates
(`lever_specs6.py`, reference 20 replicates then careful_v3 3 replicates,
`calibration_candidates_h5.jsonl`, `regrade_candidates_h5.jsonl`): the fall with G mean 0.30
(more studies past the fall), the deeper fall (reference worst 0.017 in §12.9), and a third
moderate ramp (floor 0.30, width 1.1) as the fallback. Acceptance: reference worst ≤ 0.032 on
the official seeds, and careful_v3 missing by clearly more than 0.040 in at least 2 of 3.

### 12.11 The far-tail fall is dropped from the graded sets; hidden_5 is a third moderate ramp

| Candidate for hidden_5 | reference, 20 reps: SD / worst | careful_v3, 3 reps |
|---|---|---|
| fall at 3.3, G mean 0.30 | 0.015 / 0.036 | −0.103, −0.012, −0.016 |
| fall to 0.35 at 3.5 | 0.016 / 0.033 | −0.012, −0.004, +0.013 |
| **ramp 0.30 + 0.70 Φ((t − 2.0)/1.1), G N(0.20, 0.25²)** | 0.013 / 0.030 | −0.020, **+0.134, +0.070** |

A fall in the far tail is a real trap for a free G (§12.3, §12.5: −0.06 to −0.08 in 7 of 12
fits) but the reference cannot estimate it to the precision the tolerance needs, and when the
fall is made easier to see (deeper, more mass behind it) the free-G agent sees it too. It stays
in the record as a measured trap and will be mentioned in the README, not graded. Installed
hidden_5 = normal(0.20, 0.25) × 0.30 + 0.70 Φ((t − 2.0)/1.1), law of s unchanged. The fall's
calibration rows are kept in `calibration_runs_design4_fall_h5.jsonl`.

### 12.12 Design 4 final: reference calibration and tolerance (2026-10-14)

`calibration_runs.jsonl`, 120 fits, 20 fresh replicates per hidden set (official seeds):

| | hidden_1 | hidden_2 | hidden_3 | hidden_4 | hidden_5 | hidden_6 |
|---|---|---|---|---|---|---|
| mean error | −0.006 | −0.001 | +0.002 | −0.004 | 0.000 | +0.002 |
| SD | 0.005 | 0.011 | 0.010 | 0.013 | 0.010 | 0.008 |
| worst | 0.014 | 0.020 | 0.020 | 0.029 | 0.027 | 0.018 |
| seconds, median / max (this PC, 2 processes) | 74 / 88 | 10 / 13 | 47 / 53 | 14 / 16 | 16 / 22 | 10 / 12 |

- Worst of the 120 fits: 0.0289 (hidden_4, replicate 12). All six within tolerance in the same
  replicate: 20 of 20.
- **Tolerance rule: smallest multiple of 0.005 that is at least 1.25 × the worst error:
  1.25 × 0.0289 = 0.0361 → `TOL_MEAN = 0.040`** (unchanged from design 3b; `tests/test_state.py`
  docstring updated; the facts checklist's 0.040 stays).
- The reference's bias on hidden_1 remains −0.006 (5.5 standard errors; gamma G fitted by a
  normal mixture), to be stated in the README.

Final hidden sets of design 4 (laws of s as in §12.7):

| Set | K | G (mean) | p(t) |
|---|---|---|---|
| hidden_1 | 12,000 | right-skewed gamma, shape 2 (0.20) | steps 0.15, 0.40, 1 at 0, 1.96 |
| hidden_2 | 11,000 | normal, sd 0.22 (0.12) | 0.10 + 0.90 Φ((t − 2.2)/1.0) |
| hidden_3 | 10,000 | shouldered mixture (0.235) | 0.50, 1, 0.35 at −1.5, 1.5 |
| hidden_4 | 12,000 | normal, sd 0.25 (0.15) | 0.35 + 0.65 Φ((t − 2.1)/1.0) |
| hidden_5 | 10,500 | normal, sd 0.25 (0.20) | 0.30 + 0.70 Φ((t − 2.0)/1.1) |
| hidden_6 | 11,500 | normal, sd 0.25 (0.18) | 0.45 + 0.55 Φ((t − 2.0)/0.7) |

Measured bites on the installed or identical specs (careful_v3 / quick_v3, fresh replicates):
hidden_4 +0.101, +0.112, +0.112 and +0.083, +0.103, +0.075 / +0.013, +0.105; hidden_5 −0.020,
+0.134, +0.070 / —; hidden_6 +0.049, +0.020, +0.013 / +0.025, −0.032; hidden_2 — / +0.066,
−0.007; hidden_3 — / −0.045, +0.005; hidden_1 — / −0.039, −0.041.

Real verifier on the installed data (`logs/controls_oracle_nop_design4.log`): **oracle reward 1,
13/13, 315 s; nop reward 0.**

### 12.13 Blind trial quick_v4 (Opus 5.5, effort low); careful_v4 skipped by the author

Sandbox `C:/Users/abdul/selpub_trials/quick_v4` (brief_v3 = brief_v2 with tolerance 0.040,
design-4 development files), trial prompt unchanged plus "at most two Python processes". 13 min,
10 tool calls. Program and grades in `blind_trials/quick_v4/`; log `logs/grade_quick_v4.log`.
Method: G free on 81 grid points; p a step function with cut points fixed at ±2.58, ±1.96,
±1.645, ±1, 0 and 3.5, levels in [0.1, 1]; conditional likelihood given s. Its own check
simulated only step functions at its own cut points (errors ≤ 0.023) and its report names smooth
p as an untested risk. Real verifier: **reward 0**, errors hidden_1 … hidden_6: −0.005,
**+0.130**, −0.028, +0.032, **+0.066**, **+0.052** (fails the three smooth-ramp sets).

**careful_v4 (Opus 5.5, effort high) was not run: the author decided on 2026-10-14 to skip it
and move to the remaining steps**, against the recommendation (CLAUDE.md's pass5 gate asks for
a careful trial that fails). The evidence for design 4 against a careful agent is therefore
indirect: careful_v3's program (which passed design 3b) fails every fresh replicate of design 4
(§12.8: hidden_4 +0.083 to +0.112). The README must not claim a careful trial on design 4.

Next: positive variants (6 replicates, `calibration_variants.jsonl`) and traps (4 replicates,
`calibration_traps.jsonl`); design-3b files renamed `*_design3b.jsonl`.

### 12.14 Variants, traps, instruction, partial controls; handover (2026-10-14 ~17:40, office PC → laptop)

**Positive variants** (`calibration_variants.jsonl`, copied as `calibration_runs_variants.jsonl`
for shipping; 6 replicates per set, tolerance 0.040): `ref_lite` and `ref_hq` pass all 36 fits
(worst 0.027, 6/6 replicates all-pass). **`grid_g` (free G on a grid, p by BIC-chosen ramps)
fails 2 of 6** (hidden_5: +0.117, −0.105): exactly the free-G weakness the design targets. It is
removed from `run_controls.py`'s EXPECT list (no longer a positive variant) and reported in
`calibration_table.md` and the README as the free-G route.

**Traps** (`calibration_traps.jsonl`, 4 replicates; summary `logs/calibration_traps_v4_summary.md`
and `calibration_table.md`): **all 15 traps fail every replicate** (all six sets passing in the
same replicate: 0/4 for each). Worst errors: random effects 0.202, PET-PEESE 0.186, top 10 % 0.194,
3-parameter selection 0.143, 4-step selection 0.169, flexible G with 4 / 8 conventional cells
0.176 / 0.157, normal mixture with conventional cells 0.176, fixed sieve 0.148, cross-validated
sieve 0.148, mixture G with cells 0.141, significant-only 1.297, average of RE and 4-step 0.183,
average of 4-step and flexible-G-8 0.161, steps with BIC-chosen cut points 0.134. hidden_2
alone catches all 15; hidden_4 and hidden_5 catch every flexible one.

**instruction.md** written by the author from the facts checklist (2026-10-14). Edits by Claude,
both at the author's request and to be disclosed in the AI-assistance statement: (1) double-quoted
paths, file names, column names, commands, flags and packages turned into code spans (raw `<DIR>`
and `<FILE>` would have been read as HTML); (2) the output sentence shortened to "It is the mean
of $ G $, over all studies conducted, published or not." Checked item by item against
REVIEW_CHECKS A1–A7: no defect found.

**README** Difficulty (four layers, design-4 numbers from the trap calibration) and Reference
solution rewritten; Verification is still the placeholder `VERIFICATION_SECTION`.
`evidence/blind_trials.md` (the shipped trial record) rewritten for design 4: it states quick_v4
and careful_v3's program on design-4 replicates, and explicitly that no careful trial ran on
design 4. `evidence/calibration_table.md` built (reference, variants, traps).

**Controls in the real verifier** (`controls.sh`, all 27; log `logs/controls_all_design4.log`,
results `control_results.json`): interrupted by the move after 5 of 27, all as expected:
oracle 1 (295 s), ref_lite 1 (844 s, one process), ref_hq 1 (762 s, one process),
lingering_process 1 (866 s), nop 0 (4 s). The office PC was at 100 % CPU from other sessions'
jobs during the first two; the rest ran on a quiet machine.

**Next steps, in order (laptop):**
1. `git pull`; rebuild the image (`docker build -t selpub-verifier:local tasks/task-381775/tests`).
2. Re-run all controls on a quiet machine: `bash dev/task-381775/evidence/controls.sh` from WSL
   (≈ 1.5–2 h; results merge into `control_results.json`). Every control must match EXPECT; a trap
   with reward 1 means the science must be strengthened.
3. Harbor oracle ×5 and nop with the author's instruction:
   `bash dev/task-381775/evidence/harbor.sh <absolute path to tasks/task-381775/instruction.md>`;
   then `bash dev/task-381775/evidence/regen.sh` (byte-for-byte), and the offline check
   (`--no-cache` build of `environment/`, `docker run --network none` running `solve.sh`).
   Write `evidence/runs.md`.
4. README Verification (replace `VERIFICATION_SECTION`): hidden sets and verifier mechanics
   (reward path, contract first, runner isolation), tolerance rule with numbers ("1.25 × 0.0289 =
   0.0361 → 0.040"), reference bias −0.006 on hidden_1, variants incl. grid_g, trap table, controls
   table, blind trials **exactly as run** (quick_v4 reward 0; careful_v3's program on design-4
   replicates; no careful trial on design 4), runs. Model it on `tasks/task-381774/README.md`.
5. `python dev/task-381775/evidence/ship_evidence.py`; `python tools/make_upload.py 381775`.
6. REVIEW_CHECKS item by item on the final zip.

### 12.15 Laptop: controls, Harbor, README, upload zip (2026-10-15, personal laptop)

- Pulled (41332b6 and the office PC's 087b548 with 13 interim controls); Docker started; verifier
  image rebuilt (every layer cached).
- **All 27 controls, real verifier** (`logs/controls_all_design4_laptop.log`): 25 as expected on
  the first pass. `ref_hq` and `lingering_process` scored 0, each failing only hidden_1 with no
  output (600 s limit): another session's CPU-heavy `p10.py` jobs started on the laptop at 10:34
  during those two runs. The jobs were stopped (author's permission) and both re-run on the quiet
  machine scored **1, 13/13** (1038 s, 1033 s; `logs/controls_rerun_quiet_laptop.log`). Final
  `control_results.json`: 27/27 as expected; neither reward exploit left a `reward.json`. On the
  real files hidden_2 catches all 15 traps and hidden_5 every flexible one; `steps_bic` also
  exceeds 600 s on hidden_1 and hidden_2.
- **Harbor** with the author's instruction (`logs/harbor_design4_laptop.log`): oracle ×5 reward 1
  in 5/5 (oracle 95–105 s, verifier 146–158 s, `reward.txt` only), nop 0. **regen.sh**: all six
  hidden files and `ground_truth.json` identical. **Offline check** (new `offline_check.sh`):
  `--no-cache` build 119 s, `solve.sh` with `--network none` exit 0 in 120 s, `/root/estimator`
  empty, no leaks. Record: `evidence/runs.md`.
- **README Verification** written (hidden sets, verifier mechanics, reward path, tolerance rule
  1.25 × 0.0289 = 0.0361 → 0.040, reference bias, variants incl. grid_g, 27-row controls table
  with trap calibration, blind trials exactly as run: quick_v4 reward 0, no careful trial on
  design 4, careful_v3's program on design-4 replicates). `ref_lite` and `ref_hq` have identical
  summary rows because their estimates differ by at most 2e-6 (stated). The far-tail fall of
  §12.11 is *not* mentioned: its numbers live in unshipped records.
- `ship_evidence.py`, `tools/make_upload.py 381775`: `uploads/task-381775.zip` (30 files,
  0.79 MB). REVIEW_CHECKS gone through on the zip: no defect found (environment/tests share only
  `Dockerfile` and `requirements.txt`, as in 381774; instruction unchanged; no caches, canary,
  personal data or CRLF; base images pinned by digest; every test has a docstring; the oracle has
  no `except` paths).
- Open risk (author's decision, §12.13): no careful trial on design 4; pass5 may still be passed
  by a careful Opus run.

### 12.16 Auto review FAIL 4.3 (2026-10-15): Execution contract and Reference-Object Anti-Cheat

Report (pasted by the author): every dimension passed except two blocking ones.
1. **instruction.md, Execution contract** (Checks 4 and 7): "instruction.md omits the grading
   caps of 2 CPUs and 4096 MB memory from task.toml [verifier.environment]". The CPUs/memory had
   been left out on purpose because the 2026-10-11 review called such a sentence "parity
   narration". The two verdicts conflict; the blocking Execution contract check wins. The
   writing-quality judge of this same review accepted grading-time conditions as contract-bound,
   so the caps are now stated as per-run limits in the existing limits sentence.
2. **tests, Reference-Object Anti-Cheat, Isolation**: "stdout and stderr are captured through
   pipes (test_state.py:108), and a nonzero exit does not invalidate an otherwise valid output
   file (111-120). Thus a crash can still earn reward 1."

Fixes:
- `tests/test_state.py` `_run`: stdin and stdout `/dev/null`, stderr to a file in a root-only
  `mkdtemp` directory, opened by the verifier and inherited as a descriptor (no pipes); the output
  is ignored unless `returncode == 0`; the workdir and the log dir are removed in an outer
  `finally` (previously the workdir leaked on timeout). Docstrings of `_run`, `_contract` and
  `test_output_contract` name the exit-status rule.
- `instruction.md`, **minimal factual edits by Claude at the author's request (disclose on the
  form)**: in the limits sentence "Each run has a 600-second wall-clock limit, no network access,
  …" inserted ", 2 CPUs and 4096 MB of memory" after "limit"; added the sentence "A run counts
  only if the program exits with status 0." after it. Nothing else changed.
- New control `crash_after_output` (reference answer written, then an uncaught exception; expected 0)
  in `controls.py` / `run_controls.py`; README mechanics paragraph and controls table updated.
- Prevention (all tasks): `tools/make_upload.py` now refuses an instruction without the
  `[verifier.environment]` CPUs and memory, a `[verifier.environment]` without `cpus`/`memory_mb`,
  a `test_state.py` with `capture_output=True`/`subprocess.PIPE` or without a `returncode … 0`
  check, and an instruction without the exit-status sentence. CLAUDE.md, `docs/REVIEW_CHECKS.md`
  (A1.1, A6.4, C1) and the facts checklists of 381775, 382828 and 382876 updated.
  Dry run of the new checks: 381775 passes; 381730 (pipes), 381774 (no cpus/memory in
  `[verifier.environment]`), 382876 (CPUs/memory not stated) would be refused; 382828 has no
  instruction yet.
- Re-verification (shorter path chosen by the author to save time): with the new verifier image,
  `crash_after_output` 0 (12/13 fail, "exited with status 1; output ignored"), `nop` 0, `oracle` 1
  (13/13, 118 s), `lingering_process` 1 (13/13, 804 s) (`logs/controls_exitcode.log`,
  `logs/controls_short_recheck.log`); Harbor oracle ×1 reward 1 (97 s / verifier 154 s, `reward.txt`
  only), nop 0 (`logs/harbor_short_recheck.log`). The other 24 controls keep their results from the
  previous verifier (they exit 0, so the change cannot alter them); `verifier_version` in
  `control_results.json`, README and `runs.md` say so. Full 28-control run stopped after 2 controls.
  Then `ship_evidence.py` and `make_upload.py 381775`.

### 12.17 Pass@1: both models failed; post-eval auto review FAIL 4.5 (Task Clarity, Identifiability)

Pass@1 / pass5: gpt-6-sol (max) reward 0, claude-opus-5-5 (low) reward 0 (both miss hidden_3 by
0.21). Post-eval review #457603: every dimension passed except **Task Clarity check 4,
Identifiability**: the instruction left $ G $ unrestricted (no tail or moment bound), so
$ \delta_0 $ and $ (1-10^{-6})\delta_0 + 10^{-6}\delta_{100000} $ fit the stated model, differ in mean
by 0.10 and are indistinguishable in 12,000 studies; the generator's narrower class was not
disclosed.

Fix:
- `instruction.md`, **minimal factual edit by Claude at the author's request (disclose)**: after
  "The form of $ G $ is not given." added "Its standard deviation is at most 0.5, and less than
  $ 10^{-6} $ of its mass lies outside $ [-3, 3] $." Bounds checked exactly for all nine
  literatures (`evidence/g_bounds.py` -> `g_bounds.md`, shipped): SD 0.22–0.28, largest mass outside
  $ [-3, 3] $ 3.4e-7. They imply that far-tail mass moves the mean by at most 0.0005 and are loose
  enough to say nothing about the form of $ G $ or $ p $.
- README: Difficulty sentence names both bounds; new **Identifiability** paragraph (Andrews & Kasy
  Theorem 3, the restriction, the 0.0005 bound, evidence, calibration 120/120).
- Verifier, data, oracle and controls unchanged (instruction and README only), so no re-runs.
- Prevention: `REVIEW_CHECKS.md` D1 now lists the seven Task Clarity sub-checks and the
  identifiability rules; CLAUDE.md rule; `make_upload.py` refuses a README without an
  Identifiability paragraph.

### 12.18 Port to the 2026-10-17 rules (L2 reviews #459733 / #459298 of #381730 / #382876)

The same L2 defects that rejected #381730 and #382876 were present here: no process-group kill, no
purge outside the working directory, "nothing is retained between runs" (false), old runner account,
old `task.toml` structure, storage cap not stated, network rule not enforced. Fixed:
- `tests/test_state.py`: infrastructure ported from #390027 by `tools/port_verifier.py` (no pipes,
  exit-0 rule, `os.killpg` + kill all runner processes, purge of every runner-owned file and SysV IPC
  object before/after every run, seccomp no-network filter for every launched program,
  `test_graded_offline`); contract and accuracy tests unchanged (14 checks).
- `tests/Dockerfile`: runner uid/gid 59999, no home. `task.toml`: schema 1.4 new structure
  (`turing/selective-publication-mean-effect`).
- **`instruction.md` (minimal factual edits by Claude at the author's request, disclose):** "2 CPUs
  and 4096 MB of memory" → "2 CPUs, 4096 MB of memory and 10240 MB of disk storage"; added "During
  grading, creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails with a
  permission error, and so do `io_uring` and 32-bit system calls."; ", and nothing is retained between
  runs." → ". After each run, all of its processes are stopped and every file it created, in the working
  directory, in `/tmp` or anywhere else, is deleted before the next run."
- Controls: `state_carry` added (expected 1); exit-path isolation check (`isolation_check.py`) shipped.

### 12.19 L2 review 476257 (2026-10-21, score 2, FAILED): root causes and fixes

Findings: (1) Security hard gate `no-opaque-executable`: seven `.pyc` under
`task_eval/model_{1,2}/artifacts/root/estimator/__pycache__/`; (2) Execution contract check 4: storage cap
10240 MB not stated; (3) check 5: "nothing is retained between runs" false (files under `/tmp`); (4) script
validation: old `task.toml` structure.

**Root cause of (2)-(4):** the review graded the zip uploaded on 2026-10-15. All three were fixed in the folder
on 2026-10-17 (§12.18) but could not be re-uploaded (a completed task is re-uploadable only on a rework request).
**Root cause of (1):** the agent image wrote bytecode next to the models' own modules; fixed for all tasks on
2026-10-20 (`ENV PYTHONDONTWRITEBYTECODE=1`, `NUMBA_CACHE_DIR=/tmp/numba_cache`, commit b520f48), also after
that upload.

**The folder itself was no longer uploadable**: `make_upload.py --check 381775` refused it for 8 rules added
since 10-17 (from reviews of other tasks). All ported now:
- `tests/test_state.py`: infrastructure taken whole from #392762 (current reference): strict offline probe
  (exit 0 only; every IPv4/IPv6/packet socket must fail with `EACCES`, `AF_UNIX` usable, `io_uring_setup()`
  refused; no name lookup), package allowlist guard + `test_package_allowlist`, output parsed with
  `parse_float=decimal.Decimal`, and the `--data-dir` moved to its own root-owned directory outside the working
  directory (the old `_run` put it in `work/data`, so "the working directory starts empty" was false; not flagged
  by the lint because the instruction says "start empty", not "empty working directory"). 15 checks.
- **`instruction.md` (minimal edits by Claude, DISCLOSE on the form), wording taken from the accepted rewrites
  of #392762/#393540:**
  1. "Evaluation uses six hidden literatures of the same kind and format, ..." → "The program must handle six
     additional literatures of the same kind and format, ..."; "Each contains 10,000–12,000 ..." → "Each
     additional literature contains 10,000–12,000 ...".
  2. "Each run has a 600-second wall-clock limit, 2 CPUs, 4096 MB of memory and 10240 MB of disk storage, no
     network access, and runs as an unprivileged user." → "Each run, one per additional literature, must finish
     within 600 seconds wall-clock using at most 2 CPUs, 4096 MB of memory and 10240 MB of disk storage. Runs have
     no network access and use an unprivileged user."
  3. "During grading, creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails with a
     permission error, and so do `io_uring` and 32-bit system calls." → "In every run, `socket()` fails with the
     permission error `EACCES` (`PermissionError` in Python) for every address family other than the local
     `AF_UNIX` and `AF_NETLINK`, and so do `io_uring_setup()` and every 32-bit system call (`i386`)."
  4. "A run counts only if the program exits with status 0." → "The program must exit with status 0 on each run."
  5. "After each run, all of its processes ..." → "The program must not rely on processes or files persisting
     between runs: after each run, all of its processes ..."
  6. "For each hidden literature, ... must be at most 0.040. The task receives a reward of 1 only if this check
     passes for all six hidden literatures; there is no partial credit." → "For each additional literature, ...
     must not exceed 0.040. This bound must hold on every additional literature; satisfying it on only some
     literatures is insufficient, and a single violated bound on any one literature leaves the requirement unmet."
  7. "The available environment is Python 3.11 with the standard library, `numpy==1.26.4`, ... Packages installed
     during development will not be available." → "Use only Python 3.11's standard library and `numpy==1.26.4`, ...
     Packages installed during development will not be available in these runs." (the verifier now enforces the
     list, so it is stated as a requirement).
- **Bytecode, second layer (all 18 tasks):** `ENV PYTHONPYCACHEPREFIX=/tmp/pycache` in every
  `environment/Dockerfile`; `make_upload.py` refuses its absence. `PYTHONDONTWRITEBYTECODE` alone is bypassed by
  `sys.dont_write_bytecode = False`, `compileall`, `py_compile`. Proof (`dev/shared/pyc_probe2.sh`,
  `logs/pyc_probe2.log`): after an import, a Numba `cache=True` call, all three bypass routes, `/root/estimator`
  holds only `estimate.py` and `helper.py`; 749 `.pyc` went to `/tmp/pycache`.
- New controls: `unlisted_package`, `direct_dependency`, `duplicate_key` (expected 0), `empty_workdir`,
  `logpoly` (expected 1).
- Comparator `logpoly` (`dev/task-381775/evidence/logpoly_comparator.py`, shipped): log-polynomial G (degree 2-7
  on the data's range of the [-3, 3] grid), normal-CDF transitions of p, Z(s) by FFT convolution, BIC, diagonal
  search with early stop. A first version with logistic transitions and a basis over all of [-3, 3] missed
  literature_1 by +0.039 and hidden_5 by -0.032 (logistic shape bias; gamma edge) and was replaced. Final: real
  files hidden_1-6 -0.003/+0.015/+0.007/+0.005/-0.022/-0.009, dev literature_1/2/3 -0.019/+0.018/-0.001
  (logs/logpoly_diag_v2.log); calibration 18 fits worst 0.027, 3/3 replicates all-pass; real verifier reward 1.
- Controls on the final verifier: 25 re-graded (A-D), all 34 as expected; Harbor oracle 1 / nop 0
  (2026-10-21). Zip rebuilt; `make_upload.py --check 381775` OK.
