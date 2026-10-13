# Extreme-value theory and time-series / dependence statistics: candidate task ideas

Scope: candidate TB-Science task ideas where the textbook estimator is self-consistently wrong and a
hidden structure of unstated form leaves no clean subsample. Four candidates are worked through the
brief's 12-item template (A and B survive the audit with flags; C and D are the closest options that
fail, documented with numbers), followed by a one-line "considered and rejected" list.

Conventions used below.
- Source status: **verified** = I read the source text in this session; **abstract-only** = I saw the
  abstract or a bibliographic record through search; **unverified** = cited from memory, not checked.
- **"Simulated by me"** = numbers from small numpy/scipy/numba runs made for this note (2026-10-13).
  Scripts are in the session scratchpad
  `C:\Users\abdul\AppData\Local\Temp\claude\c--Users-abdul-OneDrive-Desktop-TB-tasks\451fff9d-8e1a-4dd6-b340-478c6940050e\scratchpad\`
  (`sim_c1_tailshape.py`, `sim_c1_twocomp.py`, `c1_slow.py`, `c1_diag.py`, `sim_c2_extremal.py`,
  `sim_c3_longmem.py`, `sim_c4_garch.py`, `sim_c4_hmm.py`). Replicate counts are small (10–60);
  treat the second digit as indicative.
- Escape routes from the brief: (a) fully specified simulable model, (b) clean subset / scale band /
  window, (c) exact cancellation identity.

---

## Key question 1: Does any idea in this subfield survive all three escape routes? (overall verdict and ranking)

### Takeaway
Two ideas survive with honest flags: **A, tail shape of "ordinary events" under a hidden persistent
scale process** (new field for the author, best overall) and **B, GARCH persistence under a hidden
shifting variance level** (strong mechanics, but a structural twin of #381730 and a third finance
task). The two obvious starting points, **long memory with level shifts (C)** and the **extremal
index under declustering (D)**, fail: C is solved by one generic spectral term, D has no fair,
precise target.

### Cited Findings
- The brief's failure pattern: agents escape through a simulable model, a clean subset, or an exact
  cancellation identity; what works is a hidden structure with a healthy-looking default and no
  clean subsample — [request brief](file:///C:/Users/abdul/OneDrive/Desktop/TB-tasks/research_notes/Statistics%20task%20ideas%20agents%20fail/00_request_brief.md) (**verified**).
- The author's working tasks all share one template: a stated parametric mechanism for the target
  plus a nuisance process whose *form* is hidden and whose persistence or shape is misread as the
  target (activity regimes read as excitation; a smooth component read as smoothness; travel-day
  risk read as incubation) — [#381730 README](file:///C:/Users/abdul/OneDrive/Desktop/TB-tasks/tasks/task-381730/README.md),
  [#381774 README](file:///C:/Users/abdul/OneDrive/Desktop/TB-tasks/tasks/task-381774/README.md),
  [#382876 README](file:///C:/Users/abdul/OneDrive/Desktop/TB-tasks/tasks/task-382876/README.md) (**verified**).
- In #381730 a different persistent latent form (log-Gaussian AR(1)) passes as well as the reference,
  and a careful Opus run passed 25/25 while the low-effort run failed —
  [#381730 README](file:///C:/Users/abdul/OneDrive/Desktop/TB-tasks/tasks/task-381730/README.md) (**verified**);
  the brief lists the task among those that broke both models on the platform —
  [request brief](file:///C:/Users/abdul/OneDrive/Desktop/TB-tasks/research_notes/Statistics%20task%20ideas%20agents%20fail/00_request_brief.md) (**verified**).
- Approved TB-Science tasks (cached repository snapshot in the session scratchpad, folder `raw/`):
  the statistics folder holds `highdim-mediation-debiasing`, `small-area-equivalence`,
  `symbolic-regression`; no approved task is on extreme values, volatility models, long memory or
  rainfall statistics. Open-PR titles (snapshot dated 2026-10-13, 455 lines) matched none of
  "extreme / rainfall / tail / GARCH / volatility / long memory / Hurst / changepoint" except two
  flood-*surface* reconstruction tasks and hydrological-model calibration tasks, which are unrelated
  — [repository](https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks)
  (**verified** against the cached snapshot; the live page only showed the five domain folders).
- Simulated by me, summary of all four candidates (details in each section):

| Candidate | Default bias | Best crude-but-robust route | Flexible expert route | Verdict |
|---|---|---|---|---|
| A tail shape $ \xi = 0.10 $, n = 20,000 | POT at 90–95%: +0.08 to +0.10; all data: +0.17; KS rejects 0/40 | pair scale-invariant likelihood: SD 0.020–0.024, bias +0.006 to +0.010, but +0.058 when the scale switches every ~3 steps | latent-scale HMM with the right structure: RMSE 0.012–0.014; a single-timescale HMM is +0.036 on two-timescale data | survives, with a partial (c) |
| B GARCH persistence 0.94, T = 12,000 | +0.041 to +0.050 (SD 0.004); $ \alpha $ +0.016 to +0.035 | rolling level: sign of the bias flips with the window; $ \alpha $ stays +0.015 to +0.03 | approximate level-HMM + GARCH: persistence +0.013, $ \alpha $ −0.011 (not yet unbiased) | survives; reference still to be built |
| C long memory $ d = 0.25 $, T = 16,384 | local Whittle +0.08 to +0.31; parametric +0.03 to +0.07 | parametric Whittle with one extra low-frequency term: SD 0.008 vs oracle 0.007 | not needed | fails: (a) generic model |
| D extremal index $ \theta = 0.657 $, n = 50,000 | −0.24 to −0.51 | none | even the oracle (no nuisance) is −0.06 ± 0.05 at the 99.5% threshold | fails: no fair precise target |

### Inferences
- **Why most EVT ideas fail before the audit even starts.** EVT targets are limits (tail index,
  extremal index, $ \eta $, return levels beyond the data). If the instruction states the parametric
  family, the limit is a smooth function of a few parameters and the task is route (a). If the form
  is hidden, the limit is not identifiable from a finite sample (any slowly varying function is
  allowed), which fails fairness. If the target is moved inside the data range to make it fair, the
  empirical quantile or count is a clean crude estimator within about 2× of any parametric method.
  The only EVT design that escapes this trilemma is the author's own template: **state the tail law
  of the mechanism exactly, hide a nuisance process that is confounded with it at every threshold.**
  Candidate A is that design.
- **Why additive, second-order nuisances fail (candidate C) and multiplicative, non-Gaussian ones
  do not (A, B).** A mean shift, ramp or regime mean adds a spectrum of one generic shape
  ($ \propto \lambda^{-2} $, or a Lorentzian) to the target's spectrum, so one extra term covers every
  hidden form ("a menu covered by one general model", a failed pattern in the brief). A hidden
  *scale* enters through the shape of the conditional distribution; no second-order statistic
  separates it, the latent path has to be integrated out, and what is left over goes straight into
  the target.
- **Ranking for this subfield.** 1. A. 2. B (if a third finance task and the kinship with #381730
  are acceptable). 3. Nothing else is worth building; C is the closest and is dead by my own kill
  test. Kill tests are given at the end of A, B and C.

### Gaps
- No blind agent trial was run; "survives" means "survives my own adversarial audit and small
  simulations", not "breaks GPT-6-sol (max) and Opus 5.5 (low)".
- I could not open the individual task folders on the live GitHub page; the overlap check relies on
  the cached snapshot in the scratchpad (assumed current to 2026-10-13).

---

## Key question 2 (Candidate A): tail shape of ordinary rainfall events under a hidden persistent intensity scale

### Takeaway
A depth series $ x_t = s_t W_t $ with $ W_t $ i.i.d. generalized Pareto (shape $ \xi $ stated as the
target) and a hidden, serially dependent scale $ s_t $: every threshold, every local standardisation
and every single-timescale latent model gives a different bias, the default POT fit passes its
goodness-of-fit test with $ \hat\xi \approx 0.19 $ against a truth of 0.10, and only a latent-scale
likelihood whose structure is diagnosed from the data is both unbiased and precise. One partial
cancellation identity exists (scale-invariant likelihood of short blocks) and has to be designed out.

### Cited Findings
Literature.
- Lowering the POT threshold makes the fitted GP shape drift to positive values with smaller
  variance; the paper attributes apparent heavy tails to "the blend of extreme and nonextreme
  values" and to fluctuations of the parent distribution's parameters over time (citing Koutsoyiannis
  2004), and reports asymptotic seasonal mean shapes of 0.061–0.097 from 1,898 GHCN-Daily series,
  against 0.114 (Papalexiou & Koutsoyiannis 2013) and 0.15 (Koutsoyiannis 2004) —
  [Serinaldi & Kilsby 2014, WRR 50:336–352](https://pmc.ncbi.nlm.nih.gov/articles/PMC4016761) (**verified**, first 100,000 characters of the full text).
- Global survey of 15,137 annual-maximum daily rainfall records (40–163 years): the estimated GEV
  shape depends strongly on record length; "the Fréchet law wins" —
  [Papalexiou & Koutsoyiannis 2013, WRR 49:187–201](https://www.itia.ntua.gr/el/getfile/1306/1/documents/2012WRR_ExtremeDistributionBattle_PP.pdf) (**abstract-only**; the value 0.114 is verified only through Serinaldi & Kilsby's citation of it).
- Metastatistical extreme value (MEV) approach: extremes are derived from the full distribution of
  "ordinary" events (Weibull) whose parameters vary from year to year; reported to have smaller
  error than GEV/Gumbel and to cut high-quantile uncertainty by up to 50% —
  [Marani & Ignaccolo 2015, AWR 79:121–126](https://scholars.duke.edu/publication/1062325);
  [Zorzetto, Botter & Marani 2016, GRL 43:8076–8082](https://scholars.duke.edu/publication/1140166) (**abstract-only**).
- Superstatistics for rainfall: interacting daily and interannual fluctuations reshape rainfall
  distributions and raise the probability of extremes —
  [Porporato, Vico & Fay 2006, GRL 33, doi 10.1029/2006GL026412](https://earthref.org/ERR/95493) (**abstract-only**; the gamma-mixing detail is not confirmed from the source).
- Published remedy for non-stationary extremes: model the non-stationarity in the body of the
  process (location–scale preprocessing), then apply extreme-value methods to the standardised
  series — [Eastoe & Tawn 2009, JRSS-C 58:25–45](https://ideas.repec.org/a/bla/jorssc/v58y2009i1p25-45.html) (**abstract-only**).
- The same two-step idea in finance: filter the volatility with a GARCH pseudo-likelihood, then fit
  a GPD to the residual tail — [McNeil & Frey 2000, J. Empirical Finance 7:271–300](https://www.wu.ac.at/fileadmin/wu/d/i/statmath/Publications/Publications_Frey/Journal_Papers/evt-garch.pdf) (**abstract-only**).
- Identifiability of "hidden level + independent noise" models: in a translation hidden Markov
  model (observation = latent state + noise of unknown law) the translation parameters, the law of
  consecutive latent states and the noise law are identifiable when the joint law of consecutive
  latent states is non-degenerate — [Gassiat & Rousseau 2016, Bernoulli 22:193–212](https://dx.doi.org/10.3150/14-BEJ631);
  extended to general latent state spaces in [Gassiat, Le Corff & Lehéricy 2020, JMLR 21](https://www.jmlr.org/beta/papers/v21/19-802.html) (**abstract-only**).

Simulated by me ($ \xi = 0.10 $, n = 20,000, $ \log s_t $ with stationary SD 0.5 unless stated; 10 replicates per form; bias / SD of $ \hat\xi $).

| Estimator | jump, dwell 8 | jump, dwell 3 | AR(1), $ \phi = 0.9 $ | two timescales (jump dwell 6 SD 0.35 + AR $ \phi = 0.995 $ SD 0.35) |
|---|---|---|---|---|
| oracle (true scale known) | −0.001 / 0.004 | +0.001 / 0.008 | −0.004 / 0.006 | −0.005 / 0.004 |
| GPD fitted to all data | +0.170 / 0.007 | +0.172 / 0.011 | +0.171 / 0.012 | +0.165 / 0.016 |
| POT above 90% quantile | +0.103 / 0.023 | +0.100 / 0.024 | +0.104 / 0.024 | +0.093 / 0.025 |
| POT above 95% quantile | +0.093 / 0.060 | +0.078 / 0.021 | +0.085 / 0.036 | +0.095 / 0.033 |
| POT above 99% quantile | +0.073 / 0.100 | +0.075 / 0.090 | +0.018 / 0.076 | +0.092 / 0.084 |
| divide by rolling median (±5), GPD on all | +0.108 / 0.010 | +0.156 / 0.012 | +0.094 / 0.008 | +0.094 / 0.004 |
| divide by rolling median (±50), GPD on all | +0.154 / 0.008 | +0.172 / 0.011 | +0.148 / 0.010 | +0.093 / 0.006 |
| scale-invariant likelihood, blocks of 2 | +0.010 / 0.024 | **+0.058 / 0.027** | +0.006 / 0.020 | +0.009 / 0.024 |
| scale-invariant likelihood, blocks of 4 | +0.035 / 0.010 | +0.087 / 0.015 | +0.026 / 0.014 | +0.016 / 0.009 |
| latent-scale HMM, jump form | −0.001 / 0.012 | +0.001 / 0.013 | +0.001 / 0.014 | **+0.036 / 0.006** |
| latent-scale HMM, AR(1) form | −0.001 / 0.014 | −0.002 / 0.020 | −0.006 / 0.013 | **+0.036 / 0.007** |

- Goodness of fit of the default (simulated by me, 40 replicates per form): the GPD fitted above the
  90% and the 95% quantile gives mean $ \hat\xi $ = 0.19–0.20 and 0.17–0.19, and a Kolmogorov–Smirnov
  test at 5% rejects in 0 of 40 replicates in all four forms (2,000 and 1,000 exceedances).
- Control with a slowly varying scale (simulated by me, 12 replicates): with one scale per ~500
  observations, blocks of 8 give bias 0.000, SD 0.008 (equal to the oracle's 0.008), and the rolling
  median (±50) is +0.014 / 0.009. With one scale per ~25 observations, blocks of 4 give +0.012 / 0.007
  and the rolling median +0.07 to +0.15.
- Two-component latent scale (fast jump × slow AR(1), 153 grid states; simulated by me, only 2–4
  replicates per form because each fit took 6–18 minutes on a loaded laptop): on the two-timescale
  form $ \hat\xi $ = 0.106, 0.113, 0.092, 0.112, recovering jump probability 0.13–0.21 (true 0.167)
  and slow $ \phi $ = 0.993–0.994 (true 0.995); on AR(1) data 0.069, 0.101, 0.100, 0.103; on fast
  jumps (dwell 3) 0.079 and 0.128, with the slow component collapsing to zero variance. So the
  two-component model removes the +0.036 bias where two timescales exist, but is noisier than the
  one-component model where they do not; a reference would select the structure per dataset.

### Inferences (the 12 items)
1. **Description.** Each dataset is one file of consecutive wet-interval rainfall depths at a gauge
   (for example 20,000–40,000 wet hours, about 50 years of hourly data; columns: time index, depth in
   mm). Stated model: $ x_t = s_t W_t $, the $ W_t $ independent with survival function
   $ (1 + \xi w)^{-1/\xi} $, independent of the positive scale $ s_t $, which varies with storm type,
   season and year; its form is not given. Output: $ \xi $ (one number). Field: hydroclimatology /
   extreme-value statistics; the analyst is a hydrologist deriving design rainfall (IDF curves) or
   fitting an MEV-type model, or an extreme-value statistician. A Weibull parent with shape $ c $ as
   the target (the MEV literature's choice) works the same way.
2. **Crux.** A scale mixture of GPDs is itself almost exactly a GPD with a larger shape (a gamma
   mixture of exponential rates is exactly a Lomax law: $ \int e^{-\lambda x} \, dG(\lambda) = (1 + \theta x)^{-k} $),
   so the default POT analysis is self-consistent: stable threshold plot, clean KS/QQ, wrong by
   +0.08 to +0.10. The three natural repairs each fail differently. (i) Higher thresholds: above a
   threshold $ u $ a component with scale $ s $ has GPD excesses with scale $ s + \xi u $, so the
   components only merge when $ \xi u \gg s $; for $ \xi \approx 0.1 $ that is beyond the top 0.1%
   of the data, where the SD is already 0.08–0.10. (ii) Local standardisation: the local scale
   estimate is noisy, which is new mixing.
   (iii) A latent-scale model with one timescale: on data with a fast and a slow component it locks
   on to the slow one (fitted $ \phi $ = 0.977, jump probability 0.03) and the fast part goes into
   $ \hat\xi $ (+0.036). An agent that simulates the scale forms it imagines (seasonal, yearly, one
   AR(1)) sees its estimator pass on those.
3. **Escape-route audit.**
   - (a) Not fully specified: the law of $ W $ is stated, the process $ s_t $ is not, and the answer
     depends on getting its timescales right (table, last column).
   - (b) No clean threshold (all rows above) and no clean time window (the scale changes within
     storms).
   - (c) **Partly exists.** For a block in which the scale is constant, integrating the scale out
     with a flat prior on $ \log s $ gives the exact likelihood of the scale-free ratios. Pairs are
     nearly unbiased when the scale persists for 8 or more steps, at SD 0.020–0.024 (1.5–1.9× the
     HMM, 3–6× the oracle); with a slow scale, blocks of 8 are as good as the oracle. The identity
     fails when the scale switches every ~3 steps (+0.058) or when blocks are longer than the dwell.
     So at least two of the six hidden sets must have a fast-switching scale, and a real recording
     resolution (tipping bucket, 0.1–0.2 mm, stated) would also break exact scale invariance for
     small depths.
4. **Default method and bias.** GPD/POT above the 90–95% quantile (or MEV with yearly parameters):
   $ \hat\xi $ too large by 0.08–0.10 (0.17 if all data are used). Direction is always upward.
5. **Fair expert remedy.** Treat $ \log x_t = \log s_t + \log W_t $ as a state-space model with the
   stated emission law and integrate the scale path out (forward recursion on a grid, or a particle
   filter). The structure of $ s_t $ is read from the data, not assumed: because $ W $ is i.i.d.,
   $ \mathrm{Cov}(\log x_t, \log x_{t+h}) = \mathrm{Cov}(\log s_t, \log s_{t+h}) $ for every
   $ h \ge 1 $, so the lag covariances of the log depths show the timescales of the scale directly.
   Fit the candidate structures (one jump component, one AR component, fast × slow) and keep the
   best by BIC, as the reference of #382876 does. Published anchors: preprocessing before extremes
   (Eastoe & Tawn 2009), conditional EVT (McNeil & Frey 2000), MEV (Marani & Ignaccolo 2015). It is
   fair because nothing beyond the stated model is needed; it is not obvious because the default
   passes every diagnostic and the textbook remedies (higher threshold, deseasonalise) do not help.
6. **Precision.** At n = 20,000 the oracle SD is 0.004–0.008 (theory $ (1+\xi)/\sqrt{n} = 0.008 $);
   the right latent model has RMSE 0.012–0.014; pairs 0.020–0.027 plus form-dependent bias; a
   moment method on $ \mathrm{Var}(\log x) $ minus the extrapolated lag covariance would be about
   0.03 by my arithmetic (not simulated); POT at 99% has SD 0.08–0.10. So the expert route is about
   1.5–1.9× better than the best crude route and 6× better than "go far into the tail". A tolerance
   near 0.04 (reference worst error about 0.03) is plausible; the default misses it by 2–4×.
   **Flag:** the gap to the pair likelihood is below the 2× wanted; the fast-switching sets carry
   the exclusion, not the precision gap. At a tolerance of 0.04 the pair likelihood (bias +0.01,
   SD 0.02) would pass a slowly switching dataset about nine times in ten.
7. **Identifiability.** The noise law is known up to one parameter and the latent scale is serially
   dependent, so the model is a translation HMM in logs, identifiable even with an unknown noise law
   (Gassiat & Rousseau 2016). Empirically the HMM recovers $ \xi $, the switching rate and the scale
   SD on every single-timescale form tried.
8. **Ground truth and recipe.** Truth is the planted $ \xi $. Suggested hidden sets: $ \xi $ in
   {0.03, 0.06, 0.10, 0.13, 0.17, 0.22} (literature range 0.06–0.15); n = 20,000–40,000;
   $ \log s_t $ = seasonal harmonic (amplitude 0.2–0.4) + storm-regime jump process (mean dwell 2–10
   observations, SD 0.3–0.5) + slow AR(1) (correlation time 200–2,000 observations, SD 0.2–0.4); the
   mix of components differs by dataset (fast only; fast + slow; continuous AR; one set with almost
   no variation as a negative control). Generation is three lines of numpy.
9. **Instruction states / withholds.** States: the product model, the exact law of $ W $ and that it
   is i.i.d. and independent of the scale; that the scale is positive, serially dependent
   ("consecutive values are positively correlated") and may vary on more than one timescale; the
   recording resolution if any; the tolerance. Withholds: the form, number and timescales of the
   scale components, and its marginal law.
10. **Novelty.** No approved TB-Science task and no open PR in the snapshot is on extreme-value
    shape estimation or rainfall statistics. It is a different field from all of the author's tasks.
    The mechanism (latent persistent process integrated out by forward recursion) is the one that
    worked in #381730, applied to a distribution shape instead of a branching ratio.
11. **Risks.** (i) The block scale-invariant likelihood: must be defeated by fast-switching sets,
    and an agent may extend it to a pair mixture, which is a legitimate solution. (ii) A generic
    stochastic-volatility particle filter with two components may be what a max-effort agent writes
    first. (iii) The two-timescale bias (+0.036) is close to a tolerance of 0.04; the fast component
    needs more variance for a clear failure. (iv) "W is exactly GPD and i.i.d." is stylised;
    reviewers may ask for the Weibull/MEV framing. (v) The flexible reference was slow in my
    unoptimised prototype (minutes per fit); needs a numba forward pass with analytic structure.
12. **Scores (1–5).** Self-simulation resistance 3.5; no clean subsample 3; fairness 4; real-workflow
    realism 3.5; buildability 4; novelty 4.5.

**Kill test (≤ 2 hours).** Simulate 20 datasets for each of three forms (fast jumps with dwell 3;
fast × slow; AR(1) with $ \phi $ = 0.8). Run (i) the pair scale-invariant likelihood, (ii) a pair
mixture that allows a scale change with fitted probability, (iii) a one-component latent AR(1)
model, (iv) the BIC-selected reference. Drop the idea if (i), (ii) or (iii) has a worst error within
1.5× the reference's on all three forms.

### Gaps
- The two-component reference was run on only 3 replicates per form; its precision and its
  behaviour under BIC selection are not established.
- I did not simulate rounding, a Weibull parent, negative $ \xi $, or serial dependence in $ W $.
- Whether hydrologists would accept "$ \xi $ of the ordinary-event law" as the reported quantity
  (rather than a return level) is my judgement, not a sourced fact.
- Standard facts used without a checked source: GPD shape MLE variance $ (1+\xi)^2/n $ (Smith 1987);
  the SV-t literature's trade-off between innovation tail weight and volatility-of-volatility
  (Jacquier, Polson & Rossi 2004).

---

## Key question 3 (Candidate B): GARCH persistence when the unconditional variance level moves by a hidden process

### Takeaway
The "IGARCH effect" is a documented controversy: unmodelled shifts in the variance level drive the
fitted $ \alpha + \beta $ to one. With a hidden level process, plain GARCH is +0.04 to +0.05 too
persistent, and windowed or rolling-level repairs have a bias whose sign depends on the window while
$ \alpha $ stays biased. It is the volatility twin of #381730, which is both its strength (proven
mechanism) and its novelty problem.

### Cited Findings
Literature.
- GARCH persistence in stock-return variance is overstated when deterministic shifts in the
  unconditional variance are omitted; shown on daily stock returns and by Monte Carlo —
  [Lamoureux & Lastrapes 1990, JBES 8:225–234](https://ideas.repec.org/a/bes/jnlbes/v8y1990i2p225-34.html) (**abstract-only**).
- Unmodelled parameter changes push the estimated sum of the GARCH autoregressive coefficients
  toward one; global estimates come out near integration even when the true mean reversion lasts a
  few days — [Hillebrand 2005, J. Econometrics 129:121–138](https://ideas.repec.org/a/eee/econom/v129y2005i1-2p121-138.html);
  [working paper](https://econwpa.ub.uni-muenchen.de/econ-wp/em/papers/0301/0301003.pdf) (**abstract-only**).
- Both long-range dependence in volatility and the IGARCH effect can be explained by
  non-stationarity (changes in the unconditional variance) —
  [Mikosch & Stărică 2004, REStat 86:378–390](https://research.chalmers.se/en/publication/93924) (**abstract-only**).
- Published remedies: spline-GARCH, a slow exponential-spline level times a unit GARCH —
  [Engle & Rangel 2008, RFS 21:1187–1222](https://ideas.repec.org/a/oup/rfinst/v21y2008i3p1187-1222.html);
  multiplicative time-varying GARCH with smooth transitions —
  [Amado & Teräsvirta 2013, J. Econometrics](https://oasisbr.ibict.br/vufind/Record/RCAP_a6ee4b69a9611a5006ec69e429e31472);
  Markov-switching GARCH and its path-dependence problem (Gray 1996; Klaassen 2002; parallel
  regime-specific GARCH processes make the likelihood tractable) —
  [Haas, Mittnik & Paolella 2004, J. Financial Econometrics 2:493–530, as summarised here](https://arxiv.org/pdf/1906.07313) (all **abstract-only**; the Haas et al. description is second-hand).
- Small windows are not a clean subset: GARCH(1,1) maximum-likelihood estimates are biased
  downward in small samples and at least 500 observations are recommended —
  [Hwang & Valls Pereira 2006, Eur. J. Finance 12:473–494](https://ideas.repec.org:443/a/taf/eurjfi/v12y2006i6-7p473-494.html) (**abstract-only**, from the working-paper abstract).

Simulated by me ($ r_t = \sqrt{\tau_t h_t} \, z_t $, $ h_t = (1-\alpha-\beta) + \alpha r_{t-1}^2/\tau_{t-1} + \beta h_{t-1} $,
$ \alpha = 0.08 $, $ \beta = 0.86 $, Gaussian $ z $, T = 12,000, $ \log \tau_t $ with SD 0.6; 30 replicates;
bias / SD of $ \hat\alpha + \hat\beta $, then bias of $ \hat\alpha $).

| Estimator | level jumps, dwell 150 | level jumps, dwell 60 | smooth level, correlation time 150 |
|---|---|---|---|
| oracle (true level divided out) | −0.003 / 0.006; $ \alpha $ +0.001 | −0.002 / 0.007; +0.000 | −0.002 / 0.007; +0.001 |
| plain GARCH(1,1) | **+0.047** / 0.005; +0.016 | **+0.041** / 0.004; **+0.034** | **+0.048** / 0.004; +0.017 |
| rolling level ±25 | −0.369 / 0.060; −0.040 | −0.316 / 0.054; −0.030 | −0.366 / 0.071; −0.041 |
| rolling level ±60 | −0.057 / 0.014; +0.005 | −0.037 / 0.010; +0.021 | −0.057 / 0.011; +0.005 |
| rolling level ±125 | +0.004 / 0.012; +0.015 | +0.016 / 0.007; +0.032 | +0.004 / 0.007; +0.016 |
| rolling level ±250 | +0.030 / 0.009; +0.017 | +0.033 / 0.005; +0.034 | +0.028 / 0.005; +0.018 |
| separate windows of 250 (median) | −0.010 / 0.010; +0.015 | −0.001 / 0.012; +0.031 | +0.000 / 0.012; +0.019 |
| separate windows of 1,000 (median) | +0.032 / 0.009; +0.015 | +0.031 / 0.008; +0.033 | +0.037 / 0.007; +0.017 |

- The oracle SD of $ \hat\alpha $ is 0.005–0.006, so every windowed method's $ \alpha $ bias with
  dwell 60 (+0.021 to +0.034) is 3–6 oracle SDs.
- Self-consistency of the default (simulated by me, crude implementation): alternating "fit GARCH,
  then look for variance change points in $ r_t^2/\hat h_t $ by binary segmentation" found no change
  point when started from the plain fit (2 trial runs; the near-integrated $ \hat h_t $ has already
  absorbed the level shifts), and 1–3 change points where 78–199 exist when started from a
  segmentation of $ r_t^2 $ with a penalty inflated for volatility clustering; it ended at
  persistence +0.04. This shows that the naive repair fails, not that segmentation cannot work.
- Latent level filtered jointly with the GARCH recursion (grid HMM for $ \log \tau_t $, with
  $ h_t $ driven by the filtered $ E[1/\tau_{t-1}] $, an approximation; simulated by me):
  dwell 60, 16 replicates: persistence +0.013 / 0.009 and $ \alpha $ −0.011 / 0.009 (worst errors
  0.029 and 0.023); dwell 150, 14 replicates: persistence +0.014 / 0.014 and $ \alpha $ −0.010 / 0.005
  (worst errors 0.039 and 0.020; in this run the oracle's persistence SD was 0.010).
  A jump form and an AR(1) form for the level give the same answers within noise (AR(1): +0.014 /
  0.012 and −0.010 / 0.010 at dwell 60). Better than every windowed method on $ \alpha $ at dwell
  60, but not unbiased.

### Inferences (the 12 items)
1. **Description.** One series of 12,000–20,000 returns per dataset (daily over decades, or
   intraday bars). Stated model: a unit-mean GARCH(1,1) multiplied by a positive variance level that
   moves over time in a way that is not given. Outputs: $ \alpha $ and $ \alpha + \beta $ (or the
   half-life of a volatility shock). Field: financial econometrics; the analyst is a volatility
   modeller or risk manager.
2. **Crux.** The near-integrated default fits well: its own conditional variance tracks the level
   shifts, so standardised residuals show no remaining ARCH and no variance breaks. Any repair needs
   a bandwidth for the level, and the bias is monotone in it (too short absorbs the GARCH dynamics,
   too long leaves the shifts in). The bandwidth that happens to cancel the two for persistence
   (±125 here) depends on the level's unknown timescale and still leaves $ \alpha $ biased. An agent
   tunes the bandwidth on its own simulated level process and validates the wrong choice.
3. **Escape-route audit.** (a) The level process is unstated and matters (table). (b) No clean
   window: the regimes are unobserved and short windows carry the small-sample GARCH bias. (c) The
   autocorrelation of $ r_t^2 $ decays like $ (\alpha+\beta)^h $ plus a slowly decaying offset from
   the level; a fit on short lags with a free offset is a possible crude route. I did not simulate
   it; fourth-moment noise makes me expect an SD several times the oracle's, and it gives no handle
   on $ \alpha $. **Flag:** this route is unchecked.
4. **Default and bias.** Plain GARCH(1,1) QMLE: persistence +0.04 to +0.05 (0.98–0.99 against 0.94),
   $ \alpha $ +0.016 to +0.034, with SD 0.004, so it fails every time.
5. **Fair remedy.** Model the level as a latent process and integrate it out. The multiplicative
   form has the path-dependence problem of Markov-switching GARCH; either use a particle filter or
   state the model in the additive form $ \sigma_t^2 = \omega_t + \alpha r_{t-1}^2 + \beta \sigma_{t-1}^2 $
   (Hillebrand's and Lamoureux–Lastrapes's setting), where $ \sigma_t^2 $ is an observed term plus a
   $ \beta $-discounted sum of the latent $ \omega $ path and a two-dimensional grid filter is exact
   up to discretisation. Published anchors: spline-GARCH, TV-GARCH, MS-GARCH.
6. **Precision.** Oracle SD 0.006–0.010 on persistence and 0.005–0.006 on $ \alpha $ at T = 12,000.
   The approximate filter has SD 0.009–0.014 and 0.005–0.009 with residual bias about +0.013 and
   −0.010; windowed methods are at 0.007–0.014 around biased centres. A reference at oracle precision would exclude every windowed method on $ \alpha $ by 3×
   or more when the level moves on a scale of ~60 observations; I have not shown such a reference.
7. **Identifiability.** $ \alpha $ is the one-step response of the conditional variance to a shock
   and $ \alpha + \beta $ its decay rate; both are identified when the level is slower than the
   GARCH memory ($ 1/(1-\alpha-\beta) \approx 17 $ steps here) or differs in shape (jumps against
   geometric decay). If the level is allowed to move as fast as the GARCH component they are not.
   The instruction must bound the level's speed with a number.
8. **Ground truth and recipe.** Planted $ (\alpha, \beta) $, for example $ \alpha $ in 0.04–0.12
   and $ \alpha + \beta $ in 0.88–0.97; level = lognormal Markov jump process with mean dwell 40–300
   observations (different per dataset), log-SD 0.4–0.7, optionally plus a slow smooth component;
   Gaussian or Student-t innovations (stated).
9. **States / withholds.** States: the GARCH recursion, the innovation law, that the variance level
   changes over time, is independent of the innovations and moves more slowly than a stated bound.
   Withholds: jumps or smooth, timescale, marginal law.
10. **Novelty.** No approved or open TB-Science task on GARCH. **Flag:** it would be the author's
    third finance task, and the crux ("persistence of a hidden level read as self-excitation") is
    the crux of #381730 moved from a point process to a variance recursion.
11. **Risks.** (i) Novelty with reviewers. (ii) The reference is not yet shown to be unbiased.
    (iii) A window near ±125 is accidentally unbiased for persistence when the level's timescale is
    ~150, so persistence alone is not a safe target; $ \alpha $ must be graded and the hidden sets
    must span timescales. (iv) A max-effort agent may know spline-GARCH and MS-GARCH by name.
12. **Scores (1–5).** Self-simulation resistance 4; no clean subsample 4; fairness 3.5; real-workflow
    realism 5; buildability 3; novelty 2.

**Kill test (≤ 2 hours).** Implement the exact grid filter for the additive-$ \omega $ form. On 20
datasets at each of three level timescales (40, 100, 300), compare it with (i) a rolling level whose
window is chosen per dataset by out-of-sample likelihood, (ii) a spline level with BIC-chosen knots,
(iii) the offset-ACF fit of item 3. Drop the idea if the reference's worst error is above 0.02 on
either output, or if any of (i)–(iii) is within 1.5× of it on both outputs at all three timescales.

### Gaps
- No demonstrated unbiased reference; the additive-$ \omega $ grid filter is a design proposal.
- The offset-ACF crude route and data-driven bandwidth selection were not simulated.
- Parameter ranges for real data ($ \alpha $ 0.05–0.10, $ \beta $ 0.85–0.93 for daily equity
  indices; Lamoureux & Lastrapes's fall of mean persistence from about 0.98 to about 0.82 once
  regime dummies are added) are from memory, **unverified**.

---

## Key question 4 (Candidate C): long-memory parameter $ d $ with mean shifts of hidden form (spurious long memory)

### Takeaway
The controversy is real and the default is badly biased, but the idea fails the audit: when the
long-memory component is stated exactly, one generic low-frequency term in a Whittle fit removes
every form of mean contamination at near-oracle precision, and when short-memory noise of unknown
form is added, no method is precise. Not recommended.

### Cited Findings
Literature.
- Regime switching and long memory are easily confused, even asymptotically, when only a small
  amount of switching occurs — [Diebold & Inoue 2001, J. Econometrics 105:131–159](https://ideas.repec.org/a/eee/econom/v105y2001i1p131-159.html) (**abstract-only**).
- Occasional structural breaks produce apparent long memory in S&P 500 absolute returns —
  [Granger & Hyung 2004, J. Empirical Finance 11:399–421](https://ideas.repec.org:443/p/cdl/ucsdec/qt4d60t4jh.html) (**abstract-only**).
- A short-memory process with level shifts biases the log-periodogram estimate upward, and the
  estimate changes with the number of frequencies in a characteristic way —
  [Perron & Qu 2010, JBES 28:275–290](https://ideas.repec.org/p/bos/wpaper/wp2008-004.html) (**abstract-only**).
- Remedy 1: trimmed log-periodogram and trimmed local Whittle estimators that drop the lowest
  frequencies are consistent and asymptotically normal under random level shifts, deterministic
  shifts and trends — [McCloskey & Perron 2013, Econometric Theory 29:1196–1237](https://ideas.repec.org:443/p/bos/wpaper/wp2010-048.html);
  [Iacone 2010, JTSA 31:37–49](https://ideas.repec.org/a/bla/jtsera/v31y2010i1p37-49.html) (**abstract-only**).
- Remedy 2: a modified local Whittle estimator with an added low-frequency contamination term
  covers random level shifts, deterministic shifts and trends in one estimator, extends to additive
  noise, and has the standard limit distribution —
  [Hou & Perron 2014, J. Econometrics 182:309–328](https://ideas.repec.org/a/eee/econom/v182y2014i2p309-328.html) (**abstract-only**).
- Climate instance: homogenised temperature records show clearly less long-range dependence than
  the raw records; inserted jumps bias the estimate and homogenisation removes the bias —
  [Rust, Mestre & Venema 2008, JGR 113, doi 10.1029/2008JD009919](https://earthref.org/ERR/119652);
  [EGU 2008 abstract](https://meetings.copernicus.org/www.cosis.net/abstracts/EGU2008/06098/EGU2008-A-06098-1.pdf) (**abstract-only**).
- Homogenisation benchmarks insert random breaks with normally distributed sizes, breaks that occur
  simultaneously in several stations, outliers and local trends —
  [Venema et al. 2012, Climate of the Past 8:89–115](https://cp.copernicus.org/articles/8/89/2012/) (**abstract-only**; break frequency and size not confirmed).

Simulated by me (fractional noise with $ d = 0.25 $, T = 16,384, 60 replicates; bias / SD of $ \hat d $).

| Estimator | ~8 permanent shifts (SD 0.7σ) | regime mean, dwell 150 (SD 0.6σ) | 10 linear ramps |
|---|---|---|---|
| local Whittle, m = T^0.5 / T^0.65 / T^0.8 | +0.31 / +0.17 / +0.08 | +0.26 / +0.22 / +0.11 | +0.28 / +0.14 / +0.06 |
| parametric Whittle, FI(d), all frequencies | +0.047 / 0.028 | +0.067 / 0.009 | +0.032 / 0.012 |
| trimmed local Whittle, [T^0.5, T^0.8] | +0.003 / 0.019 | +0.038 / 0.016 | −0.001 / 0.016 |
| parametric Whittle on the top 99% / 90% of frequencies | +0.005 / 0.009; +0.002 / 0.012 | +0.027 / 0.008; +0.006 / 0.011 | +0.001 / 0.007; −0.001 / 0.012 |
| parametric Whittle, FI(d) + $ c \lambda^{-2} $ term | +0.002 / 0.008 | +0.014 / 0.008 | −0.002 / 0.007 |
| parametric Whittle, FI(d) + Lorentzian term | +0.002 / 0.008 | **+0.003 / 0.008** | −0.002 / 0.007 |
| oracle (no contamination), parametric Whittle | +0.002 / 0.007 | 0.000 / 0.007 | +0.001 / 0.006 |

- With an independent AR(1) noise ($ \phi = 0.6 $, unit innovation variance) added to the fractional
  noise (simulated by me, 60 replicates): the product model ARFIMA(1,d,0) is biased −0.06 even
  without shifts, ARFIMA(1,d,0) + $ c\lambda^{-2} $ is −0.036 / 0.018 with rare shifts and
  +0.084 / 0.026 with frequent ones, and the flexible ARFIMA(1,d,0) + Lorentzian fit has SD 0.08–0.09.

### Inferences (the 12 items)
1. **Description.** One series of ~16,000 values (daily temperature anomalies over 45 years, river
   flow, log volatility); estimate $ d $ of the long-memory component when the mean level shifts at
   unknown times in an unknown way. Climate scientists (trend significance), hydrologists (Hurst
   coefficient), econometricians.
2. **Crux (intended).** Shifts add low-frequency power that every standard estimator reads as
   memory; removing detected shifts over-corrects because long memory itself looks like shifts.
3. **Escape-route audit.** (a) **Exists.** Any rare-shift, ramp or regime-mean process has a
   spectrum $ \propto \lambda^{-2} $ above its knee, so "FI(d) + one Lorentzian term" is unbiased for
   all three hidden forms at SD 0.008 against the oracle's 0.006–0.007. The hidden form does not
   matter. (b) **Exists.** With FI(d) stated, dropping the lowest 10% of frequencies removes the
   bias at a cost of 1.6–2.0× in SD (dropping only 1% costs 1.1–1.3× but leaves +0.027 under
   frequent shifts). (c) With several stations, the cross-periodogram between stations cancels
   independent station artefacts exactly.
4. **Default and bias.** Local Whittle / GPH / DFA: +0.06 to +0.31 depending on bandwidth; full
   parametric Whittle +0.03 to +0.07.
5. **Remedy.** Hou & Perron (2014) modified local Whittle; McCloskey & Perron (2013) trimming.
   Published, generic, and found by a literature search in minutes.
6. **Precision.** Crude (trim 10%) 0.011–0.012; generic model 0.007–0.008; oracle 0.006–0.007.
   The crude route is 1.4–1.6× the generic model, below the 2× needed, and the generic model is
   itself a published default. With additive short-memory noise the gap vanishes the other way:
   nobody is precise.
7. **Identifiability.** Fine for FI(d) + shifts. With unknown short-memory noise and frequent
   shifts, $ d $ is only weakly identified at T = 16,384 (SD 0.08–0.09 for the unbiased fit).
8. **Recipe.** Davies–Harte fractional noise + shift process; trivial.
9. **States / withholds.** Would state "the mean level changes at unknown times, form not given".
10. **Novelty.** Close to the excluded "exponent of a latent process under contamination" family
    (#381774 and the anomalous-diffusion idea), at the opposite end of the spectrum.
11. **Risks.** Solved by the published generic estimator; default-following agents fail but a
    searching agent passes.
12. **Scores (1–5).** Self-simulation resistance 1.5; no clean subsample 2; fairness 3; realism 5;
    buildability 5; novelty 2.

**Kill test (already run).** "Fit FI(d) + Lorentzian by Whittle on 60 datasets per form; if its RMSE
is within 1.5× the oracle's, drop." Result: RMSE 0.008–0.009 against 0.006–0.007 (ratio 1.1–1.3) on
all three forms. Dropped.

### Gaps
- I did not test a time-domain method (joint shift detection and fractional differencing); with the
  generic spectral fit already at oracle precision it cannot change the verdict.
- The additive-noise variant was only run with one noise level; a design where the right
  three-component model is precise and all two-component models are biased may exist, but it would
  be a fully stated model (route (a)).

---

## Key question 5 (Candidate D): extremal index / mean cluster size when a hidden regime modulates the exceedance rate

### Takeaway
Each declustering method has its own bias and a hidden regime makes all of them much worse, but the
target itself is the problem: the extremal index is a limit, and even with no nuisance the best
nonparametric estimators are biased and imprecise at every usable threshold. A parametric cluster
model would fix the target and turn the task into #381730 with exceedances instead of orders.

### Cited Findings
Literature.
- The choice of declustering scheme often has a significant effect on estimates of cluster
  characteristics; the intervals estimator uses the limiting mixture law of inter-exceedance times
  and removes the need for a run length — [Ferro & Segers 2003, JRSS-B 65:545–556](https://ideas.repec.org/a/bla/jorssb/v65y2003i2p545-556.html) (**abstract-only**).
- K-gaps likelihood estimator of the extremal index; the model "requires the choice of a threshold
  and of a run parameter", and misspecification tests are proposed to choose them —
  [Süveges & Davison 2010, AoAS 4:203–221](https://arxiv.org/abs/1010.1357) (**abstract-only**; I read the arXiv abstract page).
- Semiparametric maxima estimators using sliding block maxima are more efficient than parametric
  maxima estimators — [Northrop 2015, Extremes 18:585–603](https://arxiv.org/pdf/1506.06831) (**abstract-only**).

Simulated by me ($ Y_t = 0.7 Y_{t-1} + \varepsilon_t $ with Pareto(3) innovations, for which I take
$ \theta = 1 - 0.7^3 = 0.657 $; $ X_t = s_t Y_t $ with a regime scale, log-SD 0.4; n = 50,000; 20 replicates;
bias / SD of $ \hat\theta $).

| Estimator and threshold | no nuisance (oracle series Y) | regime dwell 100 | regime dwell 30 |
|---|---|---|---|
| intervals, 98% | −0.14 / 0.02 | −0.51 / 0.02 | −0.45 / 0.03 |
| intervals, 99.5% | −0.06 / 0.05 | −0.39 / 0.06 | −0.33 / 0.06 |
| intervals, 99.8% | −0.04 / 0.06 | −0.27 / 0.09 | −0.24 / 0.10 |
| runs (r = 5), 99.5% | −0.09 / 0.03 | −0.24 / 0.06 | −0.27 / 0.06 |
| intervals after dividing by a rolling median (±25), 99.5% | — | −0.11 / 0.07 | −0.24 / 0.04 |

### Inferences (the 12 items)
1. **Description.** A long environmental series (hourly wave height, daily flow); estimate the
   extremal index $ \theta $ (reciprocal mean cluster size) while a hidden climate regime changes the
   exceedance rate. Ocean engineers, hydrologists.
2. **Crux (intended).** Regime persistence clusters the exceedances, and every declustering scheme
   reads that as serial clustering ($ \hat\theta $ too small by 0.24–0.51).
3. **Escape-route audit.** (a) Not specified. (b) No clean threshold, **but that also holds without
   the nuisance** (first column): the reference has no clean threshold either. (c) None found.
4. **Default and bias.** Intervals or runs estimator at the 98–99.5% quantile: −0.3 to −0.5.
5. **Remedy.** Standardise by a local scale, then decluster. It helps only when the regime is much
   slower than the window and leaves the sub-asymptotic bias.
6. **Precision.** The oracle's RMSE is 0.07–0.08 at best (n = 50,000). A tolerance of 0.1 on a
   quantity in (0, 1] excludes little, and no expert method is 2× better than a crude one.
7. **Identifiability.** **Fails as stated.** $ \theta $ is a limit; finite-threshold cluster
   statistics converge to it at an unknown rate. A finite-level target (mean cluster size at the
   99% level) is identifiable but then every method estimates it empirically after standardisation.
8. **Recipe.** Linear process with regularly varying innovations times a regime scale.
9. **States / withholds.** As in A. To make the target fair one must state a parametric cluster
   model (for example Poisson cluster arrivals with geometric sizes), which is a marked point
   process with a hidden rate regime, i.e. #381730.
10. **Novelty.** New topic by name, same task by structure.
11. **Risks.** Unfair target, or a clone.
12. **Scores (1–5).** Self-simulation resistance 2; no clean subsample 3; fairness 1.5; realism 4;
    buildability 2; novelty 2.5.

### Gaps
- The value $ \theta = 1 - \phi^{\alpha} $ for an AR(1) with positive regularly varying innovations
  is from memory (Embrechts, Klüppelberg & Mikosch 1997, linear processes; Chernick, Hsing &
  McCormick 1991), **unverified**. The oracle column converging toward 0.657 as the threshold rises
  is consistent with it.
- I did not try the K-gaps or sliding-block maxima estimators; they share the threshold dependence.

---

## Key question 6: Considered and rejected (idea → what kills it)

### Takeaway
Eleven further ideas from the suggested starting points fail, most of them on the EVT trilemma
(stated family → simulable; hidden family → not identifiable; in-sample target → empirical estimate)
or on a second-order cancellation.

### Cited Findings
- No estimator of the tail index can beat a rate fixed by the second-order parameter; the bound
  degenerates as that parameter tends to zero —
  [Hall & Welsh 1984, Ann. Statist. 12:1079–1084, as restated here](https://arxiv.org/pdf/1510.03617) (**abstract-only**).
- A parametric estimator of the GARCH(1,1) maximal moment exponent (the tail index) is consistent
  and asymptotically normal at rate $ n^{-1/2} $ —
  [Berkes, Horváth & Kokoszka 2003, Econometric Theory 19:565–586](https://ideas.repec.org/a/cup/etheor/v19y2003i04p565-586_19.html) (**abstract-only**).
- Most of the extremal dependence between stock returns is due to heteroskedasticity; if the true
  structure is asymptotically independent, standard models over-estimate joint extreme risk —
  [Poon, Rockinger & Tawn 2004, RFS 17:581–610](https://ideas.repec.org:443/a/oup/rfinst/v17y2004i2p581-610.html);
  [working-paper version](https://cepr.org/publications/DP2762) (**abstract-only**).
- Changepoint conclusions in climate series are sensitive to whether a trend or serial correlation
  is allowed in the model —
  [Lund, Beaulieu, Killick, Lu & Shi 2023, arXiv 2212.02674](https://arxiv.org/abs/2212.02674v1) (**abstract-only**).
- Strong-lens Time Delay Challenge: several methods reach bias below 0.03 and precision below 0.03,
  but with success fractions of only 20–40% and outliers —
  [Liao et al. 2015, ApJ 800:11](https://web3.arxiv.org/pdf/1409.1254) (**abstract-only**).

### Inferences
One line each.
1. **Hill / tail index with second-order bias, slowly varying part hidden** → not identifiable in
   finite samples (Hall–Welsh); fairness fails. With an exact Pareto law above some level it is the
   b-value escape (b).
2. **Tail index or extremal index of a stated GARCH** → (a): QMLE plus the Kesten moment equation
   gives a $ \sqrt{n} $ estimator (Berkes et al. 2003).
3. **T-year flood under mixed populations (two-component extreme value)** → a target beyond the
   data depends on the hidden mixture form (not identifiable); a target inside pooled regional data
   is estimated by the empirical quantile within about 2× of a parametric fit (b).
4. **Coefficient of tail dependence $ \eta $ or $ \bar\chi $ with a hidden copula** → a limit with
   logarithmically slow convergence for Gaussian dependence (not identifiable); with the copula
   stated, $ \eta = (1+\rho)/2 $ follows from a correlation fit (a). [Ledford & Tawn 1996, from memory.]
5. **Tail dependence inflated by common volatility ("contagion or interdependence")** → a common
   scale cancels in rank correlation and in any elliptical fit (c).
6. **Long memory of a regional climate signal from several inhomogeneous stations** → the
   cross-periodogram of two stations cancels independent station artefacts at every frequency (c).
7. **AR persistence / half-life with mean shifts (PPP puzzle, inflation persistence)** → rare shifts
   add an exactly linear-in-lag term to the variogram; a three-parameter variogram fit removes it (c)/(a).
8. **Long-run variance under mean shifts** → difference-based estimators cancel a piecewise-constant
   mean (c).
9. **Number of changepoints with dependent noise (Central England temperature debate)** → an
   integer target cannot be tolerance-calibrated, and shifts against long memory are not
   identifiable when the noise form is hidden (fairness).
10. **Red-noise spectral slope from irregular sampling (leakage, aliasing)** → the same exponent
    family as the excluded roughness tasks; a Gaussian-process likelihood handles any sampling (a).
11. **Lensed-quasar time delay with microlensing of hidden form** → minimising the roughness of the
    difference curve is a robust crude method near expert precision (b/c); multimodal likelihoods
    give outliers that make all-of-six calibration fragile; astronomy slot.
12. **Air-pollution mortality coefficient with a hidden smooth seasonal confounder** → the
    high-frequency band is clean and carries most of the exposure variance (b).
13. **Stochastic-volatility innovation tail index (SV-t)** → this is Candidate A in finance;
    rejected only as a duplicate of the excluded rough-volatility domain.

### Gaps
- Items 3, 5, 7, 8, 10 and 12 rest on my own reasoning and standard results cited from memory
  (two-component extreme value distribution, Rossi et al. 1984; Forbes & Rigobon 2002;
  difference-based variance estimators; PSRESP; Peng, Dominici & Louis 2006); none was simulated.
- I found no reliable source for a realistic break frequency and size in station temperature
  records in this session (the benchmark paper's numbers could not be read).
