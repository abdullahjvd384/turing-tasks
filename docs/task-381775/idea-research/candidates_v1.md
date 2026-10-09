# Candidate ideas v1: slot #381775, Statistics & Probability (2026-10-09)

Inputs: `RESEARCH_BRIEF.md`, `docs/REVIEW_CHECKS.md`, `docs/IDEA_GENERATION.md` and the approved
TB-Science list (fetched 2026-10-09; the statistics field holds `highdim-mediation-debiasing`,
`small-area-equivalence` and `symbolic-regression`; formal mathematics holds `finite-free-stam`,
`gen-turan-paths` and `onsager-ising-lean`; nothing on extremes, random-matrix p-values,
rare-event simulation, shuffling or formal probability). Scratch code is in `.calib_tmp/ideas/`.

## 0. The filter applied to every idea

The brief's evidence (#381730 v1–v4, #381774, #381775 v1) shows that a careful agent beats any
trap that lives inside a fully stated model. It writes a simulator, validates and repairs. An
idea survives here only if it says concretely **which of the four escape routes from that loop it
uses**:

- **(P) Precision wall.** The graded number is needed to a precision that Monte Carlo cannot
  reach in 5 h on the agent's machine, so the agent cannot tell a right method from a nearly
  right one.
- **(M) Misconceived reference.** The agent's own "truth" on simulated data is computed by the
  same flawed notion, for example a finite-threshold quantity standing in for a limit, or an
  infinite-variance Monte Carlo average. Validation then confirms the error.
- **(D) Derivation wall.** No brute force exists within the limits. Only a specific
  identity, derivation or algorithm gives the answer, and validation only shows that the agent
  has not found it.
- **(F) Formal proof.** A proof checker grades the work, so simulation is irrelevant.

Ideas that rely only on "the agent may not think of X", where X is a fixable bias visible in
self-simulation, get a self-simulation score of 1–2. Item 7 of the rubric (novelty) was checked
against the approved list; public-duplicate risk is noted per idea.

Scores: **SS** self-simulation resistance · **BC** breaks careful agents · **FA** fairness ·
**RW** real workflow · **GR** programmatic grading with an independent truth · **BU** buildable ·
**NO** novelty. Each is scored 1–5.

---

## 1. Exact far-tail p-values for Roy's largest-root test (real Wishart / MANOVA)

**Description.** The deliverable is a program `/root/solver/pvalue.py` that reads hidden test
instances. Each instance gives $ (p, m_H, m_E, x) $ for MANOVA, i.e. the largest eigenvalue
$ \theta_{\max} $ of $ (H+E)^{-1}H $ with $ H \sim W_p(m_H, I) $ and $ E \sim W_p(m_E, I) $
independent and real, or $ (p, n, x) $ for the largest eigenvalue of a real white Wishart. The
program returns $ P(\theta_{\max} > x) $. Hidden p-values span $ 10^{-2} $ to $ 10^{-14} $
(the multivariate-GWAS and array-detection range, $ 5 \times 10^{-8} $ and below), with
$ p $ up to about 20 and degrees of freedom up to a few hundred. The grade is the relative error
of every p-value, with tolerance about $ 10^{-3} $, stated.

**Crux.** The real case ($ \beta = 1 $) has $ |\Delta(\lambda)| $ in the joint density, so the
CDF is not a determinant. The exact route is de Bruijn's (1955) Pfaffian identity, which gives
Chiani's (2014, 2016) algorithm: a Pfaffian of a skew matrix of incomplete-gamma or beta
integrals built by recursions. The tail is $ 1 - \mathrm{Pf}(\cdot) $, so at $ 10^{-12} $
float64 cancels catastrophically. The expert either reformulates the tail or runs the recursion
in extended precision (the R package rootWishart, Turgeon et al., exists for exactly this
reason). The natural alternatives fail. Tracy–Widom with Johnstone's centring and logit
transform is excellent near 0.05 but drifts in relative terms deep in the tail. Saddlepoint
approximations (Butler–Paige 2011) are a few percent off. Monte Carlo stops near $ 10^{-6} $.

**Why a careful self-simulating agent still fails.**

- **(P)** Its only external check is Monte Carlo, which validates nothing below about
  $ 10^{-6} $, and the graded region is $ 10^{-8} $ to $ 10^{-14} $.
- **(D)** Without the Pfaffian identity, exact computation at $ p = 10 $–20 is impossible:
  numerical integration over a 20-dimensional ordered simplex is hopeless. TW or saddlepoint
  answers "look validated" at Monte Carlo-reachable levels and are wrong where it counts.
- An agent that knows Chiani still has to recognise the cancellation, implement the recursions
  in `decimal` or double-double, or derive a complement form, and meet a runtime limit.

These are several independent places to fail, and only internal consistency checks are
available.

**Fairness.** The quantity is completely defined (central, real, identity covariance, stated
degrees-of-freedom conventions and $ \theta $ versus $ \lambda $ parameterisation), and the
accuracy requirement is stated. The method is published and a methodical expert can do it. The
one convention to state is MANOVA $ \theta \in (0,1) $ versus $ \lambda = \theta/(1-\theta) $.

**Truth and grading.** Truth comes from an offline high-precision (mpmath, 50 digits)
implementation of Chiani's algorithm, cross-checked against:

- $ p = 1 $: the exact Beta or $ \chi^2 $ tail;
- $ p = 2, 3 $: direct high-precision quadrature of the joint density over the tail region, with
  no cancellation;
- Monte Carlo at $ 10^{-3} $;
- ideally, rootWishart run in R inside WSL as a fully independent implementation.

The grade is deterministic: relative error at most the tolerance on every instance.

**Build.** The oracle is a Python port of Chiani's algorithm with `decimal` or double-double
(the same algorithm as the truth but a different arithmetic, with truth independence coming from
the cross-checks and R). Each instance takes milliseconds to seconds; 30 to 60 instances fit
easily in 600 s on 2 CPU / 4 GB. Data are a few kB.

**Overlap.** None in TB-Science. Public code (rootWishart) exists. The verifier is offline, and
the instruction can restrict the runtime to numpy/scipy/pandas/numba plus the standard library.

**Scores.** SS 4 · BC 4 · FA 5 · RW 4 · GR 5 · BU 3 · NO 4.

**Risks.**

1. GPT-6 may know Chiani and rootWishart well. Precision handling then becomes the only barrier.
2. If the agent's sandbox has network access it could vendor mpmath. This removes the
   arithmetic barrier but not the derivation barrier.
3. A reviewer might call "1e-3 relative at 1e-12" a precision race. Answer: GWAS significance
   at $ 5 \times 10^{-8} $ across many traits needs relative, not absolute, accuracy, and
   rootWishart was written for exactly this.
4. The oracle effort is significant: Chiani's recursions differ for $ m $ odd and even.

---

## 2. Extremes of GARCH(1,1) / Kesten recurrences: tail index, tail constant, extremal index

**Description.** A program reads hidden $ (\omega, \alpha, \beta) $ and an exactly specified
innovation law, for example standardised Student-t with $ \nu $, skew-t, or a supplied discrete
law. It outputs:

- $ \kappa $, the root of $ E(\alpha Z^2 + \beta)^\kappa = 1 $;
- the Kesten–Goldie constant $ C $ in $ P(\sigma^2 > x) \sim C x^{-\kappa} $ and the return
  constant $ c_X = E|Z|^{2\kappa} C $;
- the extremal indices $ \theta_{\sigma^2} $ and $ \theta_{X^2} $.

The grade is $ \kappa $ to $ 10^{-4} $, $ C $ to 1–2 % relative and $ \theta $ to $ \pm 0.005 $.
The risk-management use is VaR scaling over $ h $-day horizons through $ \theta $.

**Crux.** All three are limits, $ x \to \infty $, with representations through the spectral tail
process (Basrak–Segers 2009; Mikosch–Stărică 2000; Davis–Mikosch 2009) and Goldie's (1991)
implicit renewal formula. The natural "simulate a long path and estimate" approach measures
finite-threshold quantities. The literal formula Monte Carlo has infinite variance whenever
$ 2\kappa \geq \nu $ (the untilted weight $ |Z_0|^{2\kappa} $) or $ \kappa \geq 2 $ (the Goldie
integrand $ \sim (A\sigma^2)^{\kappa-1} $). The expert samples the size-biased tail process
directly, or solves the stationary law deterministically for $ C $.

**Sanity check** (`.calib_tmp/ideas/garch_theta*.py`, `goldie_c.py`):

| $ (\alpha, \beta, \nu) $ | $ \kappa $ | $ \theta_{X^2} $ tilted MC (sd) | untilted formula MC, 2 reps × 2e7 | empirical, $ 5 \times 10^7 $ path, $ q = 0.9999 $: runs r=20 / r=100 / blocks |
|---|---|---|---|---|
| (0.10, 0.85, 5) | 2.083 | **0.671** (3e-4) | 0.651 / 0.600 | 0.679 / 0.646 / 0.667 |
| (0.15, 0.80, 8) | 2.159 | **0.506** (2e-4) | 0.502 / 0.503 | 0.518 / 0.497 / 0.511 |
| (0.05, 0.94, 6) | 2.349 | **0.593** (3e-4) | 0.521 / 0.662 | 0.643 / 0.488 / 0.532 |

- At $ q = 0.99 $ the empirical estimators are off by 0.1–0.3.
- The literal formula Monte Carlo is visibly unstable: 0.52 versus 0.66.
- The tilted (size-biased) estimator is precise to $ 3 \times 10^{-4} $. Its horizon cap of 59
  steps still has to be checked for the $ \beta = 0.94 $ case.
- Goldie-$ C $ naive Monte Carlo (6 reps × 2e7) has a relative spread of 0.3–1 % at
  $ \kappa \approx 2.1 $–2.35. **The infinite-variance trap is therefore mild near
  $ \kappa = 2 $**. It only bites for $ \kappa \gtrsim 3 $ (Gaussian or high-$ \nu $
  innovations, small $ \alpha $).

**Why a careful agent still fails.**

- **(M)** An agent without the tail-process formula simulates paths with known parameters,
  computes "true θ" by runs or blocks at its highest threshold, and validates against that.
  Both are biased the same way, by 0.01–0.05, with the sign depending on the tuning.
- **(P)** Hidden instances with $ \kappa \ge 3 $ make the naive Goldie Monte Carlo too slow to
  reach 2 %.

A strong agent that derives the size-biased tail process passes θ, so **BC rests mainly on $ C $
in the high-κ regime and on agents not knowing the formula**.

**Fairness.** The definitions are textbook (extremal index; regular-variation constant). State
which series ($ \sigma^2 $, $ X^2 $), one- or two-sided tails, and the exact innovation law. The
accuracy requirement is stated and justified by risk reporting.

**Truth.** Two independent routes:

- a deterministic stationary-law solver (fixed point of $ F(x) = E\,F((x-\omega)/A) $ on a log
  grid with self-consistent Pareto tail matching), giving $ C $ by Goldie's formula;
- tilted Monte Carlo with $ 10^9 $ samples, giving θ (sd about $ 10^{-4} $).

Collamore–Vidyashankar (2013) importance sampling can serve as a third check for $ C $.

**Build.** Easy: numba, seconds per instance, no data files.

**Overlap.** None.

**Scores.** SS 4 · BC 3 · FA 4 · RW 4 · GR 4 · BU 4 · NO 5.

**Risks.**

1. The tail-process formula for GARCH is in standard references, so GPT-6-max likely knows it.
2. The "precision race" objection again.
3. The tolerance must be justified independently of the oracle: calibrate it from the truth's
   own numerical error plus a stated scientific need.

---

## 3. Lean 4: Pólya's recurrence theorem for simple random walk (formal proof)

**Description.** `Polya/Defs.lean` (frozen) defines the $ 2n $-step return probability of the
simple random walk on $ \mathbb{Z}^d $ combinatorially. It is the number of step sequences
`Fin (2n) → Fin (2d)` with zero displacement divided by $ (2d)^{2n} $. `Polya/Goal.lean` states
`¬ Summable (ret 1)`, `¬ Summable (ret 2)` and `Summable (ret 3)` with `sorry`. The agent
replaces the `sorry`s. The verifier recompiles against canonical copies, runs an axiom audit
(`propext`, `Classical.choice`, `Quot.sound` only) and bans `native_decide`, axioms and
metaprogramming, as in the approved Lean tasks.

**Crux.** There are three steps.

1. Counting walks by step multiplicities, which needs multinomial and fibre-cardinality lemmas.
   This is the bijective part, and the most painful in Lean.
2. For $ d = 2 $: $ \mathrm{ret}_2(n) = (\binom{2n}{n}/4^n)^2 \ge 1/(4n) $, through Vandermonde.
3. For $ d = 3 $: $ \mathrm{ret}_3(n) \le \binom{2n}{n} 4^{-n} \max_{i+j+k=n} \binom{n}{i,j,k}
   3^{-n} = O(n^{-3/2}) $. This needs the "balanced trinomial is maximal" exchange argument and
   explicit Stirling bounds (Mathlib has the `Stirling` sequence bounds).

The estimated length is 600–1200 lines.

**Why a careful agent fails.** **(F)** Simulation is useless. A proof of this length with
non-trivial Finset bijections and asymptotic bounds is at or beyond what an agent finishes in
5 h. Opus at low effort is very unlikely to complete it; GPT-6 at max effort is uncertain.
Failure is incomplete compilation, which is unambiguous and fair.

**Fairness.** The statement is frozen and checked by the kernel. No conventions are open beyond
the frozen definitions.

**Truth.** The Lean kernel, which is fully independent.

**Build.** This is the hardest part for us.

- The oracle proof must be written by us. That takes days with a local Lean and Mathlib setup
  in WSL.
- The image (Lean toolchain plus Mathlib cache) is 5–8 GB, but the approved formal tasks show
  the platform accepts it.
- Imports are limited to combinatorics and analysis, which keeps the verifier compile at a few
  minutes and within 4 GB.

**Overlap.** Mathlib has no Pólya theorem: a code search for "Polya recurrence" found nothing,
and Mathlib/Probability has no random-walk module. Isabelle or other Lean repositories may hold
a version; check before committing. No TB overlap.

**Alternatives with the same shape:**

- **Student's theorem / Cochran.** For an i.i.d. $ N(\mu,\sigma^2) $ sample,
  $ \bar X \perp S^2 $ and $ (n-1)S^2/\sigma^2 \sim \mathrm{Gamma}((n-1)/2, 1/2) $. This is
  more "statistics" and uses Mathlib's Gaussian and Gamma API and characteristic-function
  uniqueness. The size is uncertain.
- **Kolmogorov's three-series theorem**, both directions. It is not found in Mathlib and is
  harder, at 1000+ lines.

**Scores.** SS 5 · BC 4 · FA 5 · RW 3 · GR 5 · BU 2 · NO 4.

**Risks.**

1. Oracle cost and schedule.
2. Domain fit: a reviewer may file it under formal mathematics, not statistics.
3. If GPT-6 is very strong in Lean, a 600-line proof might be done in 5 h. Mitigation: keep the
   combinatorial definition, so the multinomial-counting bijection is unavoidable.
4. Mathlib version pinning.

---

## 4. Coalescent likelihood under infinite sites: the deceptive-importance-sampling trap

**Description.** A program reads hidden DNA sequence samples (n = 20–40 haplotypes, S = 15–30
segregating sites, infinite-sites model, Kingman coalescent, constant population) and returns
the MLE of $ \theta = 4N\mu $ together with the log-likelihood at given $ \theta $ values. Truth
comes from the exact Griffiths–Tavaré recursion with memoisation, run offline (hours for the
larger sets). The grade is the log-likelihood to 0.02 and the MLE to 1 %.

**Crux.** Monte Carlo likelihood with the Griffiths–Tavaré proposal has heavy-tailed weights.
Its estimates look converged but are biased low, the canonical case in Stephens & Donnelly (2000).
The expert uses the Stephens–Donnelly proposal (or a later improvement) or an exact recursion
when the size allows.

**Why a careful agent fails.**

- **(M/P)** The agent's validation at small n against its own exact recursion passes for any
  proposal. Deception starts at the hidden sizes, where the exact recursion is out of the
  600-s budget and an importance-sampling estimate with an apparently small standard error is
  wrong.
- A careful agent who knows Stephens–Donnelly passes.

**Fairness.** Fully stated model. **Truth.** The exact recursion (independent of an
importance-sampling oracle). **Build.** Moderate: the exact recursion's state space must be
manageable offline, and the gene-tree representation (Griffiths' perfect phylogeny) is needed.

**Overlap.** None in TB. The topic is textbook in population genetics (Stephens–Donnelly is
famous), so knowledge risk is high.

**Scores.** SS 3 · BC 3 · FA 5 · RW 4 · GR 5 · BU 3 · NO 4.

**Risks.** It is well-known literature, and agents may also find exact algorithms that scale
further than expected.

---

## 5. Exact distance to uniformity for casino shuffling machines

**Description.** A program reads a shuffling procedure from a stated family. Examples are the
shelf shuffler with $ m $ shelves (Diaconis–Fulman–Holmes 2013), $ k $ passes, riffles with
given $ a $, and compositions of the two. It returns the exact total-variation and separation
distance to uniform on $ S_{52} $, and the minimal number of passes for TV ≤ 0.1. The grade is
the absolute error at most $ 10^{-6} $ and an exact integer.

**Crux.** TV on $ 52! $ points cannot be estimated from samples at all. Exactness needs a
sufficient statistic of the permutation:

- rising sequences or descents of $ \pi^{-1} $ for GSR riffles (Bayer–Diaconis);
- valleys or peaks for the shelf shuffler (closure through Stembridge's peak algebra);

together with counts of permutations by that statistic (Eulerian and peak-number recursions).

**Why a careful agent fails.** **(D/P)** Monte Carlo is useless and brute force is only possible
for n ≤ 10. A smart agent *can* discover the statistic empirically: enumerate the exact law at
n = 6–8, group permutations, guess, and verify. That is a real path to success. The derivation
of the closed form for $ m $ shelves and $ k $ passes is the barrier.

**Fairness.** Fully defined. **Truth.** Exact rational arithmetic, cross-checked by brute force
at small n and by the published DFH numbers. **Build.** Easy.

**Overlap.** DFH and Bayer–Diaconis values are published and memorable (the "seven shuffles"
result). Use unpublished parameter combinations.

**Scores.** SS 4 · BC 3 · FA 4 · RW 3 · GR 5 · BU 4 · NO 3.

**Risks.** It may read as a combinatorics puzzle (B1.4). Compositions of different shuffle
types may lack a small statistic, which leaves no truth either.

---

## 6. Overflow probability in tandem / Jackson queueing networks (state-dependent importance sampling)

**Description.** A program returns $ P(\text{total population reaches } N \text{ before
emptying}) $ for hidden d-station tandem networks (d = 2–4, N = 30–200, probabilities
$ 10^{-10} $ to $ 10^{-30} $). The grade is 5 % relative error.

**Crux.** Swap-rate importance sampling (Parekh–Walrand) has unbounded relative error when
service rates are close (Glasserman–Kou 1995). Estimates look stable and are wrong. The fix is
Dupuis–Sezer–Wang (2007) subsolution-based dynamic importance sampling, or splitting.

**Why a careful agent fails.** **(M/P)**, but there is a **fatal escape**. For d ≤ 3 the state
space (about $ N^d/d! $) is small enough for an exact sparse linear solve, which the agent can
also do. For d ≥ 5 no independent truth exists for us either.

**Scores.** SS 2 · BC 2 · FA 5 · RW 4 · GR 3 · BU 3 · NO 4. **Rejected**: there is no
asymmetry between truth and agent.

---

## 7. Far-tail p-values of quadratic forms in Gaussians (SKAT / variance-component tests)

**Description.** A program returns $ P(Q > q) $ for $ Q = \sum_j \lambda_j \chi^2_{1}(\delta_j) $
with hidden weights (hundreds of λ's taken from genotype kernels) and p-values $ 10^{-8} $ to
$ 10^{-30} $. The grade is 0.5 % relative.

**Crux.** Davies' and Imhof's inversions have an absolute-error floor around
$ 10^{-10} $–$ 10^{-15} $. Liu's moment matching is poor in the tail. Saddlepoint
(Kuonen 1999) is at about 1 %. The exact answer needs contour inversion along a tilted path in
log space.

**Why a careful agent fails.** **(P)** Moderately; saddlepoint plus a careful steepest-descent
inversion is well known in genetics (SKAT's known p-value accuracy problem).

**Scores.** SS 4 · BC 2 · FA 5 · RW 5 · GR 5 · BU 4 · NO 3.

**Risks.** It is too standard: once the agent sees the floor it fixes it with tilting.

---

## 8. Inverse first-passage: calibrating a default or firing boundary from passage times

**Description.** Data are first-passage times of Brownian motion with drift through an unknown
smooth time-varying boundary (credit default modelling, Avellaneda–Zhu; integrate-and-fire
thresholds, Zucca–Sacerdote). The deliverable is the boundary at stated times. The truth is the
planted boundary, and the grade uses an absolute tolerance from Monte Carlo calibration of a
reference estimator.

**Crux.** Simulate-and-fit methods (ABC or indirect inference with Euler crossing detection) are
biased because discrete monitoring misses crossings at $ O(\sqrt{dt}) $. The expert uses the
Volterra integral equations for the first-passage density (Peskir 2002), which are exact.

**Why a careful agent fails.** **(M)** Its simulator is biased exactly like its estimator.
However, a careful agent refines dt, sees the drift, and switches to Brownian-bridge correction
or the integral equation.

**Scores.** SS 3 · BC 2 · FA 4 · RW 4 · GR 4 · BU 4 · NO 4.

**Risks.** The tolerance depends on the reference estimator's efficiency (the oracle-tolerance
objection).

---

## 9. Stickiness estimation for sticky diffusions (interest rates at the zero lower bound; adhesion)

**Description.** High-frequency observations of a sticky-reflected Brownian motion or OU process
(Engelbert–Peskir SDE; Nie–Linetsky 2020 ZLB rates). The program estimates the stickiness and
diffusivity. The truth is planted, using exact simulation through the closed-form transition
law.

**Crux.** Naive Euler or "pause with probability p" simulators get the stickiness scaling with
dt wrong, so an agent can validate a wrong estimator against a wrong simulator. The correct
estimator is the occupation-time-to-local-time ratio with the right constant (Anagnostakis,
Lejay & Villemonais 2023), or exact-transition MLE.

**Why a careful agent fails.** **(M)** Partly. The agent can check its simulator against
closed-form occupation-time moments, and GPT-6 knows Engelbert–Peskir.

**Scores.** SS 3 · BC 3 · FA 4 · RW 3 · GR 4 · BU 3 · NO 5.

**Risks.** It is niche. The truth simulator itself is delicate. If the instruction states the
model, a careful agent derives the transition law.

---

## 10. Moment Lyapunov exponents and stability index of a parametrically excited oscillator

**Description.** For a 2-D linear SDE $ dX = AX\,dt + \sum_k B_k X\,dW_k $ (structural dynamics
under white-noise loads), compute $ \Lambda(p) $ for non-integer $ p $ and the stability index
$ \delta $ with $ \Lambda(\delta) = 0 $. The grade is relative $ 10^{-3} $.

**Crux.** Monte Carlo of $ E\|X_t\|^p $ is dominated by rare paths (intermittency) and biased low
for large $ p $. The exact answer is the principal eigenvalue of the $ p $-tilted generator of
the angular process (Arnold 1984; Khasminskii), solved by a Fourier-spectral method.

**Why a careful agent fails.** **(M)** Monte Carlo deceives at large $ p $. However, the
**anchors** are exact at $ p = 2 $ (closed second-moment equations) and accurate at small $ p $,
so a careful agent derives the eigenproblem and checks it against them.

**Scores.** SS 3 · BC 2 · FA 5 · RW 4 · GR 4 · BU 4 · NO 5.

**Risks.** It is solvable with known techniques and drifts towards engineering.

---

## 11. Marginal likelihood of finite mixtures (Chib's label-switching error)

**Description.** Hidden datasets of counts (Poisson or binomial mixtures, K = 2–3, conjugate
priors). The deliverable is the log evidence for K = 1..4 and the posterior over K. The truth is
exact by dynamic programming over per-component sufficient statistics, which is feasible
offline.

**Crux.** Chib's estimator is off by up to $ \log K! $ when the sampler does not label-switch
(Neal 1999). Harmonic-mean estimates are badly biased. Thermodynamic integration has phase
transitions.

**Why a careful agent fails.** **(M)** Partly. The agent can also find the exact DP (the
sufficient-statistic structure is visible), or validate by enumeration at small n.

**Scores.** SS 2 · BC 2 · FA 5 · RW 3 · GR 5 · BU 4 · NO 4.

---

## 12. Planted effect in real recorded noise, graded on interval coverage

**Description.** Real public background series (sensor or seismic noise, intraday returns) with
a planted transient of known amplitude. The program reports an estimate and a 95 % interval;
the grade is coverage and width over about 200 hidden injections.

**Crux.** The real noise has structure the agent cannot simulate faithfully (heteroskedastic,
long memory, glitches).

**Why a careful agent fails.** Weakly. Injection-on-top-of-dev-data lets the agent measure its
own coverage on the real noise. That is the standard astronomy workflow, and GPT-6 does it.

**Scores.** SS 2 · BC 2 · FA 3 · RW 4 · GR 3 · BU 3 · NO 3.

**Risks.** The coverage tolerance is noisy, and the licensing and provenance of the real data
must be handled.

---

## 13. Wicksell's corpuscle problem with truncation and measurement error (stereology)

**Description.** Section-circle radii from planar cuts of a sphere population, with small
circles missed below a detection limit and radii measured with error. The target is the number
density $ N_V $ and the volume fraction above a size. The truth is planted.

**Crux.** Saltykov unfolding is biased. The estimator of $ N_V $ through $ \overline{1/r} $ has
infinite variance. Truncation must be modelled.

**Why a careful agent fails.** It does not reliably: the stated process is literally simulable.

**Scores.** SS 2 · BC 2 · FA 4 · RW 4 · GR 4 · BU 4 · NO 4.

---

## 14. Extreme return levels with slow penultimate convergence

**Description.** About 60 years of daily data from a stated-class but unspecified-parameter
distribution in the Gumbel domain with Weibull-type tail (or a lognormal or normal-like tail).
The target is the 1000-year return level.

**Crux.** GPD and GEV fits see a spurious shape parameter (penultimate approximation), so
extrapolation is biased. The expert uses Weibull-tail estimators (Girard) or penultimate theory.

**Why a careful agent fails.** **(M)** Its GEV fit "validates" on simulated GEV data.
However, if the class is stated, the agent fits that class directly. If it is not stated, the
task fails A4 (an unresolved model-structure convention) and fairness.

**Scores.** SS 2 · BC 2 · FA 2 · RW 5 · GR 4 · BU 5 · NO 3.

---

## 15. Time-varying confounding: a marginal structural model parameter by construction

**Description.** Longitudinal treatment with treatment–confounder feedback. The target is the
parameter of a marginal structural model, computed exactly by counterfactual simulation from
the planted mechanism.

**Crux.** A naive Cox model with time-varying covariates is biased. IPTW or the g-formula is
correct.

**Why a careful agent fails.** It does not: this is famous (Robins), and the model is simulable.

**Scores.** SS 1 · BC 1 · FA 4 · RW 5 · GR 4 · BU 4 · NO 2 (adjacent to the approved mediation
task).

---

## 16. Best-arm identification near the information lower bound (sequential design)

**Description.** The deliverable is a policy run against hidden bandit instances inside the
verifier. The grade is error rate ≤ δ and mean samples ≤ 1.15 × the oracle's.

**Crux.** Track-and-Stop with the right thresholds versus LUCB or successive elimination, which
use 2–5 times more samples.

**Why a careful agent fails.** It does not: the environment is fully simulable and the agent can
compute $ T^*(\mu) $. The tolerance is also oracle-relative, which is a D2 risk.

**Scores.** SS 1 · BC 2 · FA 2 · RW 3 · GR 3 · BU 3 · NO 4. **Rejected.**

---

## 17. Sparse log-linear models with a non-existent MLE (facial sets)

**Description.** Sparse multi-way contingency tables. The deliverable is the extended-MLE fitted
values, the correct residual degrees of freedom and the LR p-value (Fienberg–Rinaldo 2012;
Eriksson et al. 2006).

**Crux.** IPF or Newton "converges" to a boundary point. Naive degrees of freedom are wrong, and
the facial set needs a linear-programming step.

**Why a careful agent fails.** It does not reliably, and the degrees-of-freedom convention must
be stated (A4), which reveals the crux.

**Scores.** SS 2 · BC 2 · FA 2 · RW 3 · GR 4 · BU 4 · NO 4.

---

## 18. Exact Berk–Jones / higher-criticism p-values at large n

**Description.** One-sided boundary-crossing probabilities of uniform order statistics for
n = $ 10^4 $–$ 10^5 $ and p-values down to $ 10^{-20} $ (genomic set tests, GBJ).

**Crux.** Steck determinants are unstable. The expert uses the Noé recursion or the Moscovich–
Nadler–Spiegelman (2016) $ O(n^2) $ algorithm.

**Why a careful agent fails.** It does not: Noé's recursion is positive and stable, and well
known.

**Scores.** SS 3 · BC 1 · FA 5 · RW 4 · GR 5 · BU 5 · NO 3.

---

## 19. Branching random walk maximum: the Bramson constant at finite generation

**Description.** Compute $ E M_n - (vn - \tfrac{3}{2\theta}\log n) $ in the limit for given
offspring and displacement laws, to $ 10^{-3} $.

**Crux.** Exact finite-n laws come by iterating the F-KPP recursion, but extrapolation needs the
Ebert–van Saarloos $ n^{-1/2} $ correction.

**Why a careful agent fails.** **(M)** Naive extrapolation is biased. However, the agent uses the
same recursion as the truth, so the "truth" is our own extrapolation and independence is weak.

**Scores.** SS 3 · BC 2 · FA 3 · RW 2 · GR 2 · BU 3 · NO 4.

---

## 20. Ranking

| Rank | Idea | SS | BC | FA | RW | GR | BU | NO | Escape route |
|---|---|---|---|---|---|---|---|---|---|
| 1 | §1 Roy's largest root, exact far-tail p-values | 4 | 4 | 5 | 4 | 5 | 3 | 4 | P + D |
| 2 | §3 Lean 4 Pólya recurrence/transience | 5 | 4 | 5 | 3 | 5 | 2 | 4 | F |
| 3 | §2 GARCH/Kesten extremes (κ, C, θ) | 4 | 3 | 4 | 4 | 4 | 4 | 5 | M + P |
| 4 | §4 Coalescent likelihood, deceptive importance sampling | 3 | 3 | 5 | 4 | 5 | 3 | 4 | M + P |
| 5 | §5 Shuffling-machine exact TV | 4 | 3 | 4 | 3 | 5 | 4 | 3 | D + P |
| 6 | §9 Sticky diffusion | 3 | 3 | 4 | 3 | 4 | 3 | 5 | M |
| 7 | §7 Quadratic-form far tails | 4 | 2 | 5 | 5 | 5 | 4 | 3 | P |
| 8 | §8 Inverse first passage | 3 | 2 | 4 | 4 | 4 | 4 | 4 | M |
| 9–19 | §10–§19 | ≤3 | ≤2 | | | | | | weak |

**Honest overall verdict.** No candidate is a near-certain double break.

- Every computational idea (§1, §2, §4, §5) depends on GPT-6-max *not* executing a known
  literature method correctly within 5 h. Their advantage over the failed designs is that the
  agent **cannot verify** a nearly-right answer.
- The formal-proof idea is the most reliable breaker but the most expensive to build.
- Every inference idea with a fully or literally simulable model (§8–§17) repeats the failure
  pattern in the brief and should not be built.

## 21. Prototype plans for the top 3

Before investing, each plan starts with a **cheap concept trial**. Two Opus subagents (low effort
and careful), run **outside the repo** so that CLAUDE.md does not leak hints (see the
blind-trial contamination memory), get a facts-only brief and 3 instances. We grade them by hand
against the truth. Any idea that both pass is killed before building.

### P1. Roy's largest root (§1)

1. **Truth engine.**
   - Implement Chiani's real-Wishart (2014) and MANOVA (2016) Pfaffian algorithms in mpmath at
     60 digits.
   - Cross-check: $ p = 1 $ exactly; $ p = 2, 3 $ by mpmath quadrature of the joint density over
     the tail region; Monte Carlo ($ 10^8 $) at $ 10^{-3} $–$ 10^{-4} $; if possible rootWishart
     in R inside WSL.
   - Target agreement: $ 10^{-8} $ relative.
2. **Crux bites.** For a grid of $ p \in \{5, 10, 20\} $ and degrees of freedom 30–500, measure
   the relative error at p-values $ 10^{-6}, 10^{-8}, 10^{-10}, 10^{-12}, 10^{-14} $ of:
   - (a) TW1 with Johnstone centring and logit transform (TW1 CDF via Bornemann's Fredholm
     quadrature);
   - (b) the Butler–Paige saddlepoint;
   - (c) the float64 Chiani algorithm computing $ 1 - \mathrm{Pf} $;
   - (d) Monte Carlo.

   **Keep the idea only if (a)–(c) all exceed the planned tolerance in most hidden cells.**
3. **Oracle.** Port to stdlib `decimal` or double-double numpy within the 600-s, 2-CPU budget;
   time it on the largest cell.
4. **Concept trial** as above. Kill the idea if a careful agent reaches the tolerance at
   $ 10^{-12} $.

### P2. Lean Pólya (§3)

1. Set up Lean and Mathlib (pinned) in WSL and measure the image size and the cold `lake build`
   time of a file importing only the needed modules (check the 600-s / 4-GB verifier budget).
2. Write `Defs.lean` and `Goal.lean`. Confirm by search that no Pólya formalisation exists in
   Mathlib, the Archive or the main Lean repositories.
3. **Oracle-cost probe.** Prove the $ d = 1 $ and $ d = 2 $ divergence first (estimate
   200–400 lines). If that takes more than about 2 days, switch to Student's theorem or drop
   the idea.
4. **Concept trial.** Run 2 Opus agents for 5 h each with the frozen files and a Lean
   environment. If either compiles, harden: require the $ d \ge 3 $ statement for general $ d $,
   or add the escape-probability bound.
5. Settle the domain-fit question (formal mathematics versus statistics) with the lead before
   building.

### P3. GARCH/Kesten extremes (§2)

1. **Truth.**
   - A deterministic stationary-law solver for $ \sigma^2 $ (log grid, Pareto tail matching),
     giving $ C $ by Goldie's formula.
   - Cross-check $ C $ by Collamore–Vidyashankar importance sampling and by tilted Monte Carlo.
   - Compute θ by size-biased tail-process Monte Carlo ($ 10^9 $ draws), raising the horizon cap
     until it no longer matters.
   - Target precision: $ 10^{-4} $ for θ and $ 10^{-3} $ relative for $ C $.
2. **Crux bites.** Push the hidden grid to $ \kappa \in [3, 5] $ (Gaussian or $ \nu \ge 12 $
   innovations, small $ \alpha $, $ \beta \approx 0.9 $–0.95). Measure:
   - (a) the empirical runs and blocks θ on paths of $ 10^9 $ at the best thresholds;
   - (b) the naive Goldie Monte Carlo (spread and bias over 10 reps of $ 10^8 $);
   - (c) the untilted formula Monte Carlo.

   The earlier check shows that (b) is only 0.3–1 % off at $ \kappa \approx 2.2 $, so the
   high-κ regime is required. Keep the idea only if (a)–(c) miss the tolerance in most cells.
3. **Concept trial.** Kill the idea if the careful agent derives the size-biased tail process
   and a stable $ C $.
