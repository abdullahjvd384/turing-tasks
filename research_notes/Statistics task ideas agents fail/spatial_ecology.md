# Spatial statistics, spatial point processes and statistical ecology: candidate task ideas

Researcher notes, 2026-10-13. Scope: spatial statistics, spatial / spatio-temporal point processes,
statistical ecology (abundance, occupancy, capture–recapture, distance sampling).

Labels used for every claim:
- **verified**: I read the source text in this session.
- **abstract-only**: I saw only the abstract or a search-engine summary of it.
- **unverified**: from memory; no source was opened in this session (bibliographic details must be
  checked before they go into a README).
- **simulated by me**: a quick numpy/scipy check run in this session (scripts in the session
  scratchpad: `sim_road.py`, `sim_road2.py`, `sim_trend.py`, `sim_cndd.py`). Replicate counts are
  small (5–40) and are given with each number. They are prototype evidence, not calibration.

---

## Q0. Does any idea in this subfield survive the three-escape audit? Ranking and kill tests

### Takeaway
No candidate here clearly defeats a careful agent. The subfield's famous "standard method is
wrong" results are mostly **non-identifiability** results, and the designs that restore
identifiability usually do it with an exact ratio or with auxiliary data that gives a direct
plug-in, which is escape route (c). Three ideas survive in the weaker sense of the Hawkes task
#381730: the textbook default is confidently wrong, the tempting clean subset is biased or about
2x noisier, a parsimonious guess of the hidden form is biased, and a flexible model of the
nuisance is correct. I expect low-effort agents to fail them and careful agents to pass.

### Cited Findings
- The working pattern in the author's accepted tasks is "category stated, form withheld, default
  self-consistent, flexible or diagnosed structure passes" (**verified**) —
  [task-381730 README](../../tasks/task-381730/README.md),
  [task-382876 README](../../tasks/task-382876/README.md),
  [HARDENING_PRINCIPLES](../../docs/HARDENING_PRINCIPLES.md)
- In #381730 a careful Opus run passed 25/25 with a latent AR(1) level and only the low-effort run
  failed (**verified**) — [task-381730 README](../../tasks/task-381730/README.md)
- Abundance from unmarked counts: Barker, Schofield, Link & Sauer (2018, Biometrics 74:369–377)
  state that plausible alternative models in which N is non-identifiable give data "practically
  indistinguishable" from N-mixture data, and that absolute abundance needs auxiliary data on p
  (**abstract-only**) — [USGS record](https://pubs.usgs.gov/publication/70198028)
- Capture–recapture with heterogeneity: Link (2003, Biometrics 59:1123–1130) shows that reasonable
  alternative models predict essentially identical observations from populations of substantially
  different sizes (**abstract-only**) — [USGS record](https://pubs.usgs.gov/publication/5224356)
- Approved TB-Science tasks (tree listing read 2026-10-13): statistics has
  `highdim-mediation-debiasing`, `small-area-equivalence`, `symbolic-regression`; ecology has only
  `animal-reid`. None concerns distance sampling, point-pattern density dependence or monitoring
  trends (**verified**) —
  [terminal-bench-science tasks](https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks)

### Inferences
**Ranking (my judgement, from the audits and simulations below):**

| Rank | Candidate | Why | Main weakness |
|---|---|---|---|
| 1 | C1 roadside point transects with a road-distance density gradient of unstated form | Nonparametric identifiability has a three-line proof. Default bias −46% to +44%. The obvious clean subset is the trap (biased or about 2x noisier). A monotone parametric gradient is −18% to −38% wrong on a non-monotone form | A flexible gradient is unbiased, so a careful agent that writes the 2-D likelihood passes |
| 2 | C2 conspecific density dependence (CNDD) from a static forest map with unknown dispersal kernel and unrecorded habitat | Live controversy. Four distinct defaults each fail (quadrat regression, no habitat term, coarse habitat term, thin-tailed or monotone kernel) | Identification is by functional form and is weak (SD of c 0.03–0.17 at 3,000 recruits). The free-ring kernel was not noisier than the right parametric family, so there is no precision wall |
| 3 | C3 population trend from route counts with observer turnover and a within-observer drift of unstated form | Cleanest numbers. Observer fixed effects, the usual "robust" choice, return the whole drift as trend bias with no residual signal | Once the category and the identifying assumption are stated, observer random effects plus a tenure spline is unbiased and as precise as the true form. Self-simulation resistance is low |

**Kill tests (each ≤ 2 hours, all reuse my scratch scripts):**
1. **C1.** At the intended size (about 10,000 detections), simulate 20 datasets for each of four
   gradient forms and two detection geometries. Fit (i) the clean-subset estimator with AIC over
   half-normal and hazard-rate, (ii) the joint model with a 2-parameter monotone gradient, (iii) the
   joint model with a piecewise-linear gradient. **Drop the idea if (i) or (ii) has a worst error
   within 1.5x of (iii) on every form.** Then run one low-effort blind trial: drop if it writes the
   radial-distance-and-bearing likelihood with a free gradient unprompted.
2. **C2.** Simulate 20 datasets for each of three kernel truths (hollow lognormal, 2Dt,
   gravity-plus-animal mixture) at the intended size. **Drop if "2Dt kernel + spatial smooth at the
   stated habitat scale" has a worst error within 1.5x of the free-ring reference on all three.**
   In that case only the habitat term is left, and the instruction's scale statement gives it away.
3. **C3.** No numerical test is needed (the numbers below are already decisive). Run one low-effort
   blind trial. **Drop if the agent fits observer random effects with a tenure smooth.** Keep only
   if it chooses observer fixed effects or the first-year dummy.

### Gaps
- I could not run blind agent trials, so "low effort fails, careful passes" is a prediction, not
  a measurement, for all three candidates.
- I found no candidate with the #382876 property that a flexible nuisance model is too noisy
  while the right sparse structure is precise. In C1 and C3 the flexible model is as precise as
  the true form. In C2 it was on the two smooth kernels, and the mixture kernel was too noisy to
  judge (5 replicates).

---

## C1. Roadside point transects: animal density when points sit on a road and density depends on distance from the road in an unstated way

### Takeaway
Conventional distance sampling silently absorbs a road-related density gradient into the detection
function. In my simulation it returned 54% to 144% of the true density with a healthy-looking fit.
The joint distribution of radial distance and bearing identifies both functions nonparametrically.
The agent has to see that the obvious fix, keeping only animals beyond the road's influence,
cannot anchor the detection function.

### Cited Findings
- Marques, Buckland, Borchers, Tosh & McDonald (2010), "Point transect sampling along linear
  features", Biometrics 66(4):1247–1255: the abstract says large bias may result if samplers are
  not randomised and the analysis fails to account for non-uniformity, with a simulation and an
  Irish hare road survey (**abstract-only**) —
  [St Andrews portal](https://research-portal.st-andrews.ac.uk/en/publications/point-transect-sampling-along-linear-features/),
  [IDEAS record](https://ideas.repec.org/a/bla/biomet/v66y2010i4p1247-1255.html)
- Marques, Buckland, Bispo & Howland (2013), "Accounting for animal density gradients using
  independent information in distance sampling surveys", Stat. Methods Appl. 22:67–80, extends
  the likelihood when auxiliary data on the gradient exist (**abstract-only**) —
  [St Andrews portal](https://research-portal.st-andrews.ac.uk/en/publications/accounting-for-animal-density-gradients-using-independent-informa/)
- Double-observer methods are not a way round the problem: Buckland, Laake & Borchers (2010,
  Biometrics 66:169–177) say double-observer data carry the same inherent problems under
  heterogeneity as conventional mark–recapture (**abstract-only**) —
  [St Andrews repository](https://research-repository.st-andrews.ac.uk/handle/10023/1928)

### Inferences

**Worked template (12 items)**

1. **Description.** A wildlife biologist or quantitative ecologist analyses a roadside
   point-transect survey (spotlight counts of hares or deer, roadside bird points). Per dataset:
   `points.csv` (about 400 points on straight road sections, visits per point) and
   `detections.csv` (point id, radial distance r in metres, bearing θ relative to the road
   direction), about 10,000–16,000 detections, truncated at w = 300 m. Target: the density
   away from the road, D∞ (animals per km², for x ≥ X). Optional second number: the mean relative
   density within 50 m of the road, (1/50) ∫₀⁵⁰ d(x) dx.
2. **Crux.** Detections follow the intensity K·D∞·d(r|sin θ|)·g(r)·r dr dθ, where d(x) is the
   relative density at perpendicular distance x from the road (d = 1 for x ≥ X) and g is the
   detection function with g(0) = 1. Three natural routes fail:
   - *Conventional distance sampling on r.* A hazard-rate or half-normal key absorbs d into the
     shape of g. Radial distances alone cannot separate the two functions, so the direct symptom
     is a non-uniform bearing distribution, which standard analyses never examine. (I did not
     test whether a radial goodness-of-fit test flags the misfit.) The agent's own simulator
     places animals uniformly, so it confirms the estimator.
   - *Clean subset (detections with x > X).* That region contains no detection with r < X, so g is
     seen only on (X, w) and its anchor g(0) = 1 is reached by parametric extrapolation.
   - *A parametric guess for d* (monotone "avoidance"). The agent validates it on its own monotone
     simulations. It is biased when the truth is non-monotone, for example a verge strip of high
     density in front of an avoidance zone.
3. **Escape-route audit.**
   - (a) *Simulable model:* partly. The category is stated, so an agent can simulate guesses of d.
     Its simulator then encodes its own guess of the form. Only a free-form d is safe.
   - (b) *Clean subset:* fails when g falls off within X (σ = 90 m, X = 150 m: ratio 0.25, or
     divergence). **Partly exists** when detection is wide and the road effect short (σ = 150 m,
     X = 100 m): with the correct key it is unbiased but about 2x noisier (SD 0.14–0.16 against
     0.06–0.08), and with a half-normal key it is +27% biased. The hidden sets must include the
     first geometry.
   - (c) *Cancellation:* at fixed r the bearing ratio f(r,θ)/f(r,θ′) = d(r|sin θ|)/d(r|sin θ′|)
     cancels g exactly. This identity is the identification itself, not a shortcut: it yields d,
     and d must then be carried into the radial fit. No identity gives D∞ without estimating d.
4. **Default method and bias (simulated by me).** Ratio D̂/D∞, true detection hazard-rate
   (σ = 90 m, b = 3.5), w = 300 m, X = 150 m, n ≈ 2,000 detections, 40 replicates:

   | Estimator | no gradient | smooth avoidance | verge strip + avoidance | attraction |
   |---|---|---|---|---|
   | CDS, hazard-rate key (true family) | 1.00 (sd 0.04) | **0.54** (0.02) | **0.81** (0.03) | **1.44** (0.05) |
   | CDS, half-normal key | 0.98 (0.03) | **0.57** | **0.78** | **1.32** |
   | clean subset x > X, half-normal | **0.24** | **0.25** | **0.26** | **0.25** |
   | clean subset x > X, hazard-rate | diverges | diverges | diverges | diverges |
   | joint, monotone 2-parameter d | 0.99 (0.08) | 1.01 (0.10) | **0.62** (0.02) | 0.98 (0.07) |
   | joint, free d (piecewise linear, 30 m knots) | 0.96 (0.11) | 1.00 (0.10) | 0.99 (0.12) | 0.98 (0.10) |
   | joint, free d (9 steps, fine near the road) | 0.96 (0.12) | 0.99 (0.09) | 0.98 (0.13) | 0.98 (0.11) |

   Second geometry (σ = 150 m, X = 100 m, 25 replicates), avoidance / verge: CDS hazard-rate
   0.75 / 0.91; CDS half-normal 0.95 / 1.14; clean subset with hazard-rate 0.97 (sd 0.16) /
   1.00 (0.14); clean subset with half-normal 1.27 / 1.28; clean subset with AIC 0.98 (0.16) /
   1.07 (0.18); monotone d 1.02 / **0.82**; free d 1.00 (0.07) / 1.00 (0.06).
5. **Expert remedy.** Maximise the joint likelihood of (r, θ) with a free-form d on [0, X] (step
   function or piecewise-linear log d, fixed at 1 beyond X) and a detection key chosen by AIC,
   profiling D∞ out: D̂∞ = n / (K ∫₀ʷ g(r) r [4 ∫₀^min(r,X) d(x)/√(r²−x²) dx + 4(π/2 − asin(X/r))] dr).
   It follows the published idea of modelling the gradient jointly with detection (Marques et al.
   2010), and it is derivable from the Poisson-process likelihood in an afternoon. It is not
   obvious because bearings are normally discarded in point-transect analysis.
6. **Precision.** All joint estimators have a relative SD of 0.06–0.13 at n = 2,000. A 1/√n
   scaling (my extrapolation, not simulated) gives about 0.03–0.06 at n = 10,000, so a tolerance
   near ±12% is plausible. The default biases (−46% to +44%), the monotone-d bias on the verge
   form (−18% to −38%) and the clean-subset errors are then all outside it. The only
   crude-but-unbiased method, the clean subset with the right key in the second geometry, is
   about 2x noisier.
7. **Identifiability (my derivation, not a published theorem).** Suppose g·d = g′·d′ on
   {0 ≤ x ≤ r ≤ w}. Then g(r)/g′(r) = d′(x)/d(x) for all x ≤ r, so both sides are constant. The
   constant is 1 because d = d′ = 1 on [X, w], which needs X < w. Hence g = g′ and d = d′, and D∞
   follows from the count. This requires g(0) = 1, a straight road near each point, exact bearings
   and detection that depends on r only.
8. **Ground truth and recipe.** Draw animals as a Poisson process with intensity D∞·d(x) around
   each point, thin by g(r), record (r, θ). Truth is D∞ by construction. Six hidden sets: no
   gradient; smooth avoidance to 30% at the road; verge strip (0–8 m at 2.2x) plus avoidance;
   attraction (2.2x at the road); narrow-shoulder detection with avoidance; wide detection with a
   short road effect. Detection scales 60–150 m, X = 100–150 m, w = 300 m.
9. **Instruction states / withholds.** States: points lie on straight roads; detection depends
   only on distance from the observer and is certain at zero distance; density may depend on
   distance from the road and does not beyond X metres (number given); the bearing convention;
   truncation; the tolerance. Withholds: the form of d (monotone or not, sign, sharpness), the
   detection family.
10. **Novelty.** No approved task on distance sampling. The published method is one Biometrics
    paper with a parametric gradient; I found no public code for a free-form version.
11. **Risks.** (i) Too easy for a careful agent: the joint likelihood is short once bearings are
    used. (ii) Free-form fits were 4% low with no gradient at n = 2,000 (0.955, standard error
    0.018), so check small-sample bias at the real size. (iii) My joint fits were given the true
    hazard-rate family; key selection adds error I did not measure. (iv) The required n is larger
    than most real roadside surveys.
12. **Scores (1–5).** Self-simulation resistance 3; no clean subsample 4; fairness 4; realism 4;
    buildability 5; novelty 4.

**Hardening lever.** Grade the near-road relative density as a second number. It depends on the
sharp verge structure that a monotone or over-smooth d misses.

### Gaps
- The exact likelihood and gradient family of Marques et al. (2010), and their simulated bias
  figures, were not read: the publisher page is paywalled and the Academia copy returned 403. A
  search summary attributed to that copy says the non-uniform hare models gave densities over
  100% larger than conventional ones and that sighting angles carry the information; that
  summary flagged its own "key takeaways" as possibly machine-generated, so treat both as
  **unverified**.
- Road-effect distances: from memory, meta-analyses report effect zones of hundreds of metres for
  birds and kilometres for large mammals (Benítez-López, Alkemade & Verweij 2010, Biol. Conserv.
  143:1307; Forman & Alexander 1998) — **unverified**. If true, "no effect beyond 150 m" is
  realistic only for some taxa.
- Not simulated: detection-key selection inside the joint model, bearing rounding, datasets at
  n = 10,000.

---

## C2. Conspecific negative density dependence (CNDD) from a static stem map, with an unknown seed-dispersal kernel and unrecorded habitat

### Takeaway
The field itself documents that the standard static analysis manufactures density dependence.
With mapped adults and recruits the strength c is identifiable through the contrast between
additive seed input and multiplicative survival, but each shortcut is wrong in its own direction.
Identification is weak, which is the main risk.

### Cited Findings
- Detto, Visser, Wright & Pacala (2019), Ecology Letters 22(11):1923–1939: regression dilution
  from error-prone predictors means conspecific NDD "is often overestimated in recruitment
  analyses" and "can be erroneously detected when absent", while survival analyses typically
  underestimate it. The abstract proposes no specific correction (**abstract-only**) —
  [Princeton record](https://collaborate.princeton.edu/en/publications/bias-in-the-detection-of-negative-density-dependence-in-plant-com/),
  [Smithsonian record](https://repository.si.edu/handle/10088/98991)
- The dispute around LaManna et al. (2017, Science): Hülsmann & Hartig (2018, Science 360,
  eaar2435) argue the CNDD–abundance correlation may be a methodological artefact; Chisholm & Fung
  (2018, Science 360, eaar4685) argue the recruitment estimator is systematically biased; LaManna
  et al. replied to both (**abstract-only**) —
  [ForestGEO commentary page](https://forestgeo.si.edu/commentary1),
  [LaManna et al. response](https://experts.umn.edu/en/publications/response-to-comment-on-plant-diversity-increases-with-the-strengt/)
- Kernel families are unsettled: Bullock et al. (2017, J. Ecol.) fitted 11 functions to 168
  empirical kernels; exponential-power and log-sech did best, 2Dt and power law moderately,
  log-normal and Weibull poorly, Gaussian very poorly, and no function was best for all datasets
  (**abstract-only**) — [NERC archive](https://nora.nerc.ac.uk/id/eprint/515569/)
- Muller-Landau, Wright, Calderón, Condit & Hubbell (2008, J. Ecol.) estimated dispersal for 41
  tree species on Barro Colorado Island from 19 years of data in 188 seed traps on a 50-ha plot
  with a hierarchical Bayesian model (**abstract-only**) —
  [AGRIS record](https://agris.fao.org/search/fr/records/65dfeedc0f3e94b9e5ddb767)

### Inferences

**Worked template (12 items)**

1. **Description.** A forest or quantitative community ecologist analyses one species in a
   stem-mapped plot (ForestGEO type, 1000 × 500 m). Per dataset: `adults.csv` (x, y; 400–800
   reproductive trees, mapped in the plot and a 100 m buffer) and `recruits.csv` (x, y;
   10,000–20,000 saplings in the core). Target: c, where a seed landing at s survives with
   probability proportional to exp(−c·C(s)) and C(s) = Σ_adults exp(−|s − a| / 8 m).
2. **Crux.** Three processes tie recruits to adults, and they are confounded at short range:
   - seed input S(s) = Σ k(|s − a|), a positive association whose kernel k is unknown;
   - shared unrecorded habitat, a positive association that masks CNDD;
   - CNDD itself, negative.

   Each shortcut runs cleanly and returns a plausible number. A quadrat regression of recruits on
   adults shows "CNDD" whether or not it exists. A kernel model without a habitat term returns
   the wrong sign. A habitat smooth of the scale the agent happens to simulate confirms itself. A
   monotone kernel fitted to a seed shadow that is hollow at the trunk books the hollow as CNDD.
   (I did not examine residual diagnostics for any of these fits.)
3. **Escape-route audit.**
   - (a) *Simulable model:* partly. The kernel and the habitat field are hidden, and the agent's
     simulator uses its own kernel family and its own habitat scale.
   - (b) *Clean subset:* none for c. Far from adults C ≈ 0, so there is no information on c; near
     adults all three processes act. **Flag:** the habitat term has a scale-band escape. If the
     instruction says site conditions vary only beyond L metres, small-block fixed effects remove
     habitat, and I expect them to cost little because C varies on 8 m (not simulated). What
     remains is the kernel-versus-c trade-off.
   - (c) *Cancellation:* none in static data. A second life stage (seedling to sapling survival)
     would cancel kernel and habitat exactly, so it must not be supplied. If C used a hard radius,
     recruit density would jump by e^(−c) at exactly that radius (a regression-discontinuity
     escape), so C must be a smooth weight.
4. **Defaults and biases (simulated by me).** 500 × 500 m, 5 m cells, about 200 habitat-clustered
   adults, 3,000 recruits, habitat correlation length about 90 m, fits with a 9 × 9 cosine
   habitat basis, 5–7 replicates per row, mean ĉ (sd):

   | Kernel truth, true c | Gaussian | exponential | 2Dt | log-normal | free rings | quadrat Ricker (20 m)* |
   |---|---|---|---|---|---|---|
   | hollow log-normal, 0.5 (7 reps) | 0.12 (0.08) | 0.62 (0.06) | **0.64** (0.05) | 0.55 (0.03) | 0.50 (0.04) | 0.59 |
   | hollow log-normal, 0.0 (6 reps) | −0.25 (0.07) | 0.08 (0.04) | **0.09** (0.06) | 0.01 (0.05) | −0.02 (0.07) | **+0.27** (0.24) |
   | 2Dt, 0.5 (6 reps) | −0.13 (0.28) | 0.42 (0.15) | 0.44 (0.11) | 0.42 (0.11) | 0.39 (0.11) | 0.39 |
   | gravity + animal mixture, 0.5 (5 reps) | −1.16 (0.65) | −0.12 (0.38) | 0.55 (0.17) | 0.45 (0.16) | 0.32 (0.17) | 0.36 |

   *The quadrat coefficient is per adult in the quadrat, a different scale from c; the row that
   matters is c = 0, where it reports positive "CNDD" (range −0.05 to +0.58).

   Habitat term, one dataset (1000 × 500 m, 400 adults, 6,000 recruits, true kernel supplied, true
   c = 0.5): no habitat term ĉ = **−0.05**; 9 × 5 cosines (125 m half-wavelength) **0.31**; 17 × 9
   cosines **0.57**. The same data without a habitat effect gave 0.52–0.56 for every basis.
5. **Expert remedy.** A spatially explicit recruitment model: Poisson likelihood for recruit
   counts on a fine grid with log-intensity η(s) + log Σ_a k(|s − a|) − c·C(s), where k is free
   (non-negative ring heights, or a family chosen by likelihood from a set that includes
   non-monotone shapes) and η is a spatial term finer than the stated habitat scale. This joins
   inverse modelling of seed shadows with a neighbourhood crowding term. Both are standard in
   forest ecology (**unverified**: Ribbens, Silander & Pacala 1994, Ecology 75:1794; Clark et al.
   1999, Ecology 80:1475; Comita et al. 2010, Science 329:330); the combination with a free
   kernel is derivable.
6. **Precision.** Weak. The SD of ĉ is 0.03–0.05 for the hollow kernel, 0.11 for 2Dt and 0.17
   for the mixture, at 3,000 recruits. The free-ring kernel was as precise as the correct
   parametric family on the first two. So a correct flexible method exists and is not noisier,
   and there are no crude-but-unbiased competitors: the crude methods are biased by 0.09–0.14
   (monotone kernel on a hollow truth), by 0.2–0.5 (coarse or missing habitat term), or have the
   wrong sign (Gaussian kernel).
7. **Identifiability (my derivation, not a published theorem).** With one isolated adult,
   k′(r) = k(r)·exp(Δ·w(r)) reproduces the data for any shift Δ in c, where w(r) = exp(−r/8), so
   c is **not** identified from isolated adults. With two adults at distances r₁, r₂ the same
   substitution would require k₁e^(−Δw₂) + k₂e^(−Δw₁) = k₁ + k₂ for all pairs, which forces Δ = 0.
   So c is identified only through locations reached by several adults, by the contrast between
   additive seed input and multiplicative survival. Both properties, the exact form of C and a
   lower bound on the habitat scale must be stated.
8. **Ground truth and recipe.** Simulate a smooth Gaussian habitat field; adults as a Poisson
   process with intensity ∝ exp(0.8·H); seeds from each adult with kernel k; survival
   ∝ exp(−c·C + 0.6·H). Truth is c by construction. Hidden sets vary the kernel (hollow
   log-normal with median 14 m; 2Dt with u = 150 m², p = 1.2; a mixture of a 4 m Gaussian and a
   fat-tailed 2Dt), the habitat scale (60–150 m) and c (0 to 0.8, one set at 0).
9. **Instruction states / withholds.** States: the exact C(s) and the meaning of c; seed input
   adds over adults with equal fecundity and an isotropic kernel; unrecorded site conditions
   affect both adults and recruits and vary only over more than L metres (number measured from
   the generator); plot and buffer geometry; the tolerance. Withholds: the kernel form, the
   habitat field's form and strength, fecundity.
10. **Novelty.** No approved task on point patterns or forest ecology. The published debate is
    about quadrat regressions; I found no public benchmark or code for this formulation.
11. **Risks.** (i) Identification rests on functional form; a reviewer may call the convention
    list long. (ii) Weak identification gives wide tolerances unless recruit numbers are large;
    the mixture kernel may be too noisy to grade. (iii) The free-ring fit looked low on the
    mixture kernel (0.32, standard error 0.08) because 5 m cells cannot resolve a 4 m component;
    the build needs exact point-process quadrature or finer cells. (iv) All fits on the 2Dt truth
    sat slightly low (0.39–0.44, standard error 0.05), probably residual habitat masking; not
    resolved. (v) Static-pattern CNDD is itself criticised, so realism reviewers may ask why no
    dynamic data are given.
12. **Scores (1–5).** Self-simulation resistance 3; no clean subsample 4; fairness 3; realism 4;
    buildability 3; novelty 5.

### Gaps
- Not read in this session: the LaManna et al. (2017) estimator details, what Detto et al.
  recommend beyond the abstract, and CNDD magnitudes in Comita et al. (2010). The Ricker-type
  quadrat regression I simulated is my reading of that approach from memory — **unverified**.
- Replicate counts are 5–7, so biases under about 0.08 are not established.
- Not tested: edge effects from unmapped adults outside the plot, fecundity that varies with tree
  size, and recruit numbers of 10,000 or more.

---

## C3. Population trend from route counts with observer turnover and a within-observer change of unstated form

### Takeaway
When an observer's counting efficiency drifts with years of service, any model with observer
fixed effects returns the drift as population trend, exactly and with no residual signal, because
tenure equals year minus start year. The trend is identified only by comparing observers of
different tenure in the same year. The trap is strong for defaults but weak against an agent that
simulates a drift.

### Cited Findings
- Farmer, Leonard, Mills Flemming & Anderson (2014), Ecology and Evolution 4(12):2563–2576: BBS
  counts fell with years since an observer's first season, by 34.1% to 66.5% over 39 years
  depending on vocalisation group; current BBS analysis "does not consider length of service" as
  a covariable apart from the first-year start-up effect; the authors excluded first-year data
  and used observer random intercepts (**verified**, full text read through a summariser) —
  [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC4203298)
- The same paper's abstract reports declines for 4 of 6 vocalisation groups (59 of 64 species)
  while its Results describe six of eight groups; the paper does not reconcile the two counts
  (**verified**) — [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC4203298)
- Sauer, Peterjohn & Link (1994), Auk 111:50–62: observer differences in 50% of 369 species;
  observers in later years tended to count more birds than those in earlier years
  (**abstract-only**) — [USGS record](https://pubs.usgs.gov/publication/5222733)
- Kendall, Peterjohn & Sauer (1996), Auk 113:823–829: dropping each observer's first year lowered
  the unweighted trend estimate for 415 of 459 species, significantly for 213 (**abstract-only**)
  — [USGS record](https://pubs.usgs.gov/publication/5223223)

### Inferences

**Worked template (12 items)**

1. **Description.** A quantitative ecologist or monitoring statistician (breeding-bird-survey
   type). Per dataset: `counts.csv` (route, year, observer id, count), about 1,500 routes over 40
   years with staggered starts and each observer serving one route. Target: the log-linear
   population trend in % per year.
2. **Crux.** Model: log μ = α_route + β·t + b_observer + f(tenure) + noise, with
   tenure = t − start_observer. With observer fixed effects the linear part of f is perfectly
   collinear with β·t, so the fit assigns it to the trend and the residuals against tenure are
   flat. The hierarchical default (observer random effects plus a first-year indicator) removes
   only a third of the bias. An agent that simulates a start-up effect and validates "fixed
   effects + early-tenure dummies" gets a clean result on its own data.
3. **Escape-route audit.**
   - (a) *Simulable model:* **partly open.** An agent that puts any sustained drift into its
     simulator sees the fixed-effects bias at once and moves to random effects. Only agents that
     simulate a start-up effect, or none, are caught.
   - (b) *Clean window:* ignoring observers is unbiased only if the tenure distribution is
     stationary. Using years ≥ 20 leaves a bias of −0.11 to −0.26 %/yr under the two decline
     profiles and raises the SD from 0.07 to 0.10–0.12.
   - (c) *Differencing:* within-observer differences are the trap itself. No identity removes f
     without the cross-sectional comparison.
4. **Defaults and biases (simulated by me).** Linearised Gaussian model on the log scale, 600
   routes × 40 years, about 2,500 observers, observer SD 0.25, residual SD 0.30, true trend −1.00
   %/yr, 30 replicates. Bias in %/yr (approximate SD in brackets, nearly the same in every column):

   | Estimator | no drift | first-year only | start-up + 1.2 %/yr decline | learning over 5 years | decline after year 12 |
   |---|---|---|---|---|---|
   | route effects only (sd 0.07) | +0.02 | +0.06 | **−0.27** | **+0.20** | **−0.27** |
   | route effects only, years ≥ 20 (sd 0.11) | +0.06 | +0.06 | −0.11 | +0.07 | **−0.26** |
   | observer fixed effects + first-year dummy (sd 0.05) | 0.00 | 0.00 | **−1.20** | **+0.44** | **−1.30** |
   | observer random effects + first-year dummy (sd 0.05) | +0.01 | +0.01 | **−0.80** | **+0.29** | **−0.87** |
   | observer random effects + first-year + linear tenure (sd 0.07) | +0.01 | +0.01 | +0.01 | −0.02 | −0.03 |
   | observer random effects + flexible tenure (sd 0.07) | +0.01 | +0.01 | +0.01 | +0.01 | +0.01 |

   Worst error of the flexible model over 30 replicates: 0.15 %/yr. The simulated decline of
   1.2 %/yr sits at the low end of Farmer et al.'s 34–66% over 39 years, which is 1.1–2.8 %/yr on
   the log scale (my conversion).
5. **Expert remedy.** A mixed model with route effects, observer random intercepts and a flexible
   function of years of service. Farmer et al. (2014) recommend accounting for observer age; the
   model is standard and derivable. It is not obvious because fixed effects are the usual robust
   choice and here they destroy identification.
6. **Precision.** The flexible model matches the true-form model (SD 0.067 both), so nothing is
   lost to flexibility. Every simpler estimator is biased by 0.2–1.3 %/yr against a worst error of
   0.15. No crude-but-unbiased estimator exists.
7. **Identifiability.** This is an age–period–cohort structure. The linear trend is identified
   only if observers' baseline skill is independent of their start year, which the instruction
   must state. Under that assumption the drift is identified from same-year contrasts between
   observers of different tenure.
8. **Ground truth and recipe.** As simulated, with Poisson counts on top: route means of 5–60
   birds, observer SD 0.2–0.3, tenure lengths from a mixture of short-serving and long-serving
   volunteers, staggered route starts, trend −3 to +2 %/yr. Six hidden sets: no drift,
   first-year only, steady decline, learning, late decline, learning plus late decline.
9. **Instruction states / withholds.** States: one observer per route-year; efficiency may change
   with years of service; baseline skill is independent of start year; trend is log-linear; the
   tolerance. Withholds: the form of the tenure effect.
10. **Novelty.** No approved task on monitoring trends.
11. **Risks.** (i) Too easy once the category is stated (audit (a)). (ii) The identifying
    assumption contradicts Sauer et al. (1994), who report that later observers counted more;
    with both a cohort drift and a tenure drift the trend is not identifiable. (iii) My check is
    linear-Gaussian with the true variance ratio supplied; a Poisson mixed model must be
    confirmed.
12. **Scores (1–5).** Self-simulation resistance 2; no clean subsample 4; fairness 4; realism 3;
    buildability 5; novelty 4.

### Gaps
- Link & Sauer's hierarchical BBS model (observer random effects with a first-year indicator) is
  described from memory and from Farmer et al.'s statement — **unverified** against the primary
  paper (Link & Sauer 2002, Ecology 83:2832).
- I did not find a published simulation of the fixed-effects collinearity bias in this setting;
  the −1.20 %/yr figure is mine.

---

## Considered and rejected (idea → escape route that kills it)

### Takeaway
The caller's starting points mostly fail the identifiability filter, and their identifiable
variants fail on an exact ratio or a direct plug-in. I rejected seventeen.

### Cited Findings
- N-mixture: visit-specific detection is overspecified and absolute abundance needs auxiliary data
  on p (**abstract-only**) — [Barker et al. 2018](https://pubs.usgs.gov/publication/70198028)
- Heterogeneous capture probabilities: population size is not identifiable (**abstract-only**) —
  [Link 2003](https://pubs.usgs.gov/publication/5224356)
- Trail-based occupancy: standard estimates are substantially biased under Markov spatial
  dependence between replicates, and a Markov spatial-process model removes most of it
  (**abstract-only**) —
  [Hines et al. 2010](https://www.uvm.edu/~tdonovan/Occupancy%20Exercises/Exercise18/Hines_et_al_2010_TigersOnTrails.pdf)
- Spatial confounding: spatial random-effect models are biased under unmeasured spatial
  confounding, and bias is reduced only when the confounder varies more smoothly than the
  exposure (**abstract-only**) —
  [Paciorek 2010](https://projecteuclid.org/journals/statistical-science/volume-25/issue-1/The-Importance-of-Scale-for-Spatial-Confounding-Bias-and-Precision/10.1214/10-STS326.pdf),
  [Dupont, Wood & Augustin, spatial+](https://arxiv.org/abs/2009.09420v1)
- Double-observer distance sampling has the same heterogeneity problem as mark–recapture
  (**abstract-only**) — [Buckland, Laake & Borchers 2010](https://research-repository.st-andrews.ac.uk/handle/10023/1928)

### Inferences
One line each. The reasoning is mine unless a source is cited above.

1. **Binomial N-mixture with unmodelled detection heterogeneity** → not identifiable from counts.
   With auxiliary detection data on a subset of visits, mean abundance is (mean count)/(mean
   detection), an exact ratio (c) that needs no model of the heterogeneity.
2. **Closed capture–recapture with individual heterogeneity** → not identifiable (Link 2003).
3. **Capture–recapture with misidentification "ghosts"** → ghosts are singletons. True captures
   thinned by a time-varying error rate still follow model M_t, so fitting M_t to histories with
   two or more captures is exact (b/c), whatever the form of the error rate.
4. **Occupancy with heterogeneous or abundance-induced detection** → not identifiable; it is the
   occupancy analogue of Link's result (**unverified**: Royle 2006, Biometrics 62:97).
5. **Trail occupancy with correlated spatial replicates** → if independence beyond a stated lag is
   given, ψ = (mean detection rate)² / (mean co-detection rate of far-apart segment pairs), an
   exact identity (c). If it is not given, ψ depends on the unstated dependence form.
6. **Mark–recapture distance sampling, full versus point independence** → not identifiable with
   unrecorded heterogeneity at distance zero; fully specified, route (a), if every covariate is
   recorded.
7. **Responsive movement with a tracker platform** → the textbook robust estimator exists
   (**unverified**: Buckland & Turnock 1992, Biometrics 48:901).
8. **Inhomogeneity versus clustering in one point pattern (Thomas or LGCP with hidden
   environment)** → not identifiable from one pattern. With replicates or two types sharing the
   environment, the ratio of within-type to cross-type pair correlation cancels it exactly (c).
   With a stated scale separation it is a scale band (b). It is also the spatial twin of #381730.
9. **Species richness / unseen species** → only lower bounds are identifiable (**unverified**:
   Mao & Lindsay 2007, Ann. Statist.).
10. **Matérn range and variance under infill** → only the microergodic parameter is identifiable
    (**unverified**: Zhang 2004, JASA 99:250). Estimating it under measurement noise is the
    "latent roughness plus noise" pattern that already failed.
11. **Regression coefficient under spatial confounding** → identifiable only by scale separation,
    which is a band (b), and every valid estimator uses the same band, so there is no precision gap.
12. **Spatial-lag (spillover) coefficient with spatially correlated unobservables of unknown
    form** → maximum likelihood for the lag model is biased upward, but instrumenting with
    neighbours' covariates is an exact robust moment condition (c) (**unverified**: Kelejian &
    Prucha 1998). What is left is an efficiency contest. The closest reject.
13. **Space–time interaction (Knox-type) with population shift** → a control series cancels the
    population term (c); also close to the Hawkes task.
14. **Natal dispersal distance and true survival from a finite study area** → the kernel mass
    beyond the area is confounded with survival nonparametrically. With a stated family, resighting
    effort is estimable directly from adult histories and plugged in (c).
15. **Camera-trap encounter models or line transects of moving animals with telemetry** → fully
    simulable once stated (a): agents can resample the supplied tracks.
16. **Spatial capture–recapture density with misspecified kernel, heterogeneity or transience** →
    the default is reported to be robust, so there is no trap (**unverified**: Efford & Mowat
    2014, Ecology 95:1341; Royle et al. 2016).
17. **Presence-only plus survey data with unknown sampling bias** → too close to the excluded
    preferential-sampling task, and the survey data alone are a clean subset (b).

### Gaps
- The references marked unverified in this list were not opened in this session.
- I did not simulate any rejected idea. Items 3, 5 and 12 rest on short derivations that should
  be checked numerically before anyone relies on them to dismiss a variant.
- ETAS-type and disease-clustering designs were not explored beyond item 13, because every variant
  I could construct reduced to the Hawkes structure of #381730.
