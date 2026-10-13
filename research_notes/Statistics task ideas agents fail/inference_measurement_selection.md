# Measurement error, selection, mixtures, meta-analysis, empirical Bayes, surveys, climate/metrology: candidate tasks

Researcher notes for the brief in `00_request_brief.md`. Scope: mathematical statistics and statistical
modelling where the textbook estimator is self-consistently wrong and a hidden structure of unstated
form leaves no clean subsample.

Conventions used below.

- **verified** = I read the source text in this session. **abstract-only** = I saw only the abstract,
  a repository record or a search summary. **unverified** = cited from memory, not re-read; check
  before relying on it.
- **"simulated by me"** = numbers from quick numpy/scipy scripts written for these notes (scripts are in
  the session scratchpad, not in the repo). They are small runs (3 to 30 replicates), meant to size
  effects, not to calibrate anything.
- Candidate 1 was simulated in two passes. The first (3 replicates) used a numerical-gradient optimiser
  for the parametric selection models that stopped early, so it is not quoted. All candidate 1 numbers
  below come from the second pass (9 replicates per scenario, fixed optimiser).

---

## Does any idea in this subfield survive the three-escape audit?

### Takeaway
One idea survives with only a partial flag: the **mean true effect of a literature under selective
publication of unknown form with non-normal heterogeneity** (candidate 1). Two more survive in a weaker
sense (candidates 2 and 3): their defaults fail badly, but a careful agent that goes straight to a
nonparametric fit of the hidden function passes some of the time. Most other ideas in this subfield die
on identifiability, which is a fourth failure mode the brief does not list but which dominates here.

### Cited Findings
- Approved statistics tasks in TB-Science are `highdim-mediation-debiasing`, `small-area-equivalence`
  and `symbolic-regression` (verified, folder listing read today). None overlaps with the candidates
  below. — [TB-Science statistics folder](https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks/mathematical-sciences/statistics)
- `small-area-equivalence` is a survey task (design-based estimates plus a joint predictive
  distribution for unsampled areas, with Fay-BRR replicates), so a second survey task must be clearly
  different in kind (verified from the task page summary). — [small-area-equivalence](https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks/mathematical-sciences/statistics/small-area-equivalence)
- The author's working tasks share one recipe: a stated model, one nuisance whose form is withheld, a
  default that is biased, a "natural flexible" alternative that is also biased or too noisy, and a
  structure that a diagnostic can find (verified, local READMEs of tasks 381730, 381774, 382876).
- The Tully-Fisher task was passed by a careful agent that noticed the hidden structure (a sign change
  of the skewness) in the data and modelled a width-dependent mixture (verified, local README of task
  382828). Hidden structure that is visible in a first-look plot does not hold.

### Inferences
- In this subfield the three escape routes are joined by a fourth killer: **the hidden form makes the
  target non-identified** (population size under heterogeneous capture, latent-class diagnostic
  accuracy, zero inflation versus overdispersion, small systematic station breaks, asymmetric
  rounding). About half of the starting points in the assignment fail for this reason, not for (a),
  (b) or (c).
- The surviving pattern is "selection plus deconvolution": two unknown functions that are separately
  identified only through a design variable (study precision in candidate 1, call attempt in candidate
  2). There the textbook parametric pair is biased, a fully nonparametric pair is consistent but about
  2x noisier, and every subset of the data carries its own bias.
- Regression-type targets (a slope) under measurement error are killed by exact identities (replicate
  as instrument, higher-order cumulants). Distribution-type targets (a tail fraction) are not, which is
  why candidate 3 asks for a tail fraction.
- The acceptance rule in the brief ("each model fails at least one of about 5 attempts") is much weaker
  than "a careful agent always fails". Candidates 2 and 3 may meet the platform rule while failing the
  author's stricter blind-trial rule.

### Gaps
- No blind agent trial was run for any candidate. All statements about what GPT-6 or Opus would do are
  predictions from the pattern in the author's READMEs.
- I did not open the READMEs of `highdim-mediation-debiasing` and `symbolic-regression`; the overlap
  check rests on their names, the brief's description and the folder listing.

---

## Candidate 1: mean true effect of a literature under selective publication of unknown form

### Takeaway
The data are the published estimates and standard errors of one literature; the target is the mean
true effect over all studies that were run. Both the publication rule and the distribution of true
effects have unstated forms. Every textbook corrector, including the standard selection model, returns
a stable, plausible, wrong mean: each is off by 0.08 to 0.22 in at least three of five simulated
scenarios, on a true mean of 0.20 (simulated by me). The most precise studies are not a clean subset.

### Cited Findings
- **Identification (verified).** Andrews and Kasy, Theorem 3: latent studies with estimate
  $X \sim N(\Theta, \sigma^2)$, publication probability $p(X/\sigma)$, $\Theta$ independent of
  $\sigma$, and the support of $\sigma$ containing an open interval. Then $p(\cdot)$ is identified up
  to scale and the distribution of $\Theta$ is identified. The argument: the distribution of $X$ at a
  larger $\sigma$ must be the smaller-$\sigma$ distribution convolved with normal noise; deviations
  identify $p$. — [Andrews and Kasy 2019, AER 109(8)](https://www.aeaweb.org/doi/10.1257/aer.20180310); text read in the [NBER working paper w23298](https://www.nber.org/papers/w23298)
- **What the published applications assume (verified).** Step functions for $p$ "with jumps at
  conventional critical values, and possibly at zero", normalised to $p = 1$ for $z > 1.96$, and a
  parametric family for true effects (gamma for $|\Theta|$, or a t distribution). They report that
  moment estimators nonparametric in the effect distribution give similar results in their data. — same source
- **Sizes and selection strengths (verified).** Minimum-wage meta-study: "a thousand estimates drawn
  from 37 studies" (Wolfson and Belman data); insignificant results about 30% as likely to be published
  as significant negative-employment results, sign allowed to matter. Economics lab experiments: the
  table note reads an estimate of 0.029 as insignificant results being 2.9% as likely to be published.
  Deworming: 22 estimates, insignificant results more likely to be included. — same source
- **Meta-regression is not a corrector (verified).** Andrews and Kasy, Lemma 4 and the text after it:
  the intercept of the regression of $X$ on $\sigma$ recovers the mean effect only when there is no
  selection; it is a valid test, not a valid estimate. — same source
- **No method wins (abstract-only).** Carter, Schönbrodt, Gervais and Hilgard compared random effects,
  trim-and-fill, WAAP-WLS, PET-PEESE, p-curve, p-uniform and the three-parameter selection model across
  heterogeneity, publication bias and questionable practices; no method performed well everywhere, and
  they recommend sensitivity analysis. — [Carter et al. 2019, AMPPS 2(2)](https://forrt.org/curated_resources/correcting-for-bias-in-psychology-a-comp/)
- **PET-PEESE limits (abstract-only, 2016 draft).** PET-PEESE performs poorly with few studies, small
  samples and very high heterogeneity. — [Stanley 2017 draft](https://www.hendrix.edu/uploadedFiles/Departments_and_Programs/Business_and_Economics/AMAES/Limitations%20of%20PET-PEESE.pdf)
- **p-curve and p-uniform under heterogeneity (abstract-only).** They do reasonably in the restrictive
  homogeneous setting and poorly in realistic settings; Hedges-type selection models do better. — [McShane, Böckenholt and Hansen 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5117126)
- **Top-10% estimator (abstract-only).** Averaging the 10% most precise estimates "greatly reduces"
  selection bias when significance is the publication criterion. — [Stanley, Jarrell and Doucouliagos 2010 (working-paper version)](https://www.deakin.edu.au/__data/assets/pdf_file/0009/897345/2009_13.pdf)
- **Trim-and-fill under heterogeneity (secondary source).** The Cochrane Handbook cites Terrin et al.
  2003 and Peters et al. 2007 for poor performance under substantial between-study heterogeneity. — [Cochrane Handbook 10.4.4.2](https://training-noproxy.cochrane.org/handbook/archive/v5.1/chapter_10/10_4_4_2_trim_and_fill.htm)
- **A live controversy with these ingredients (verified).** Nudge literature: random-effects estimate
  0.43 [0.38, 0.48]; after a Bayesian model-averaged bias adjustment 0.04 [0.00, 0.14]; the same letter
  notes heterogeneity "implies that some nudges might be effective" even with evidence against the
  mean. — [Maier et al. 2022, PNAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC9351501)
- **Random-effects step-function selection model (abstract-only).** One-tailed p-value steps within a
  random-effects model; the title promises a robustness study, whose results I could not read. — [Hedges and Vevea 1996](https://ideas.repec.org/a/sae/jedbes/v21y1996i4p299-332.html)

### Inferences

**1. Description.** Each dataset is one literature: a table of $K$ published estimates with their
standard errors (`estimate`, `std_error`), $K$ of a few thousand. Behind it, studies were run with true
effects $\theta_i$ drawn from a distribution $G$, independently of the study's standard error $s_i$;
each study reported $y_i \sim N(\theta_i, s_i^2)$ and was published with a probability that depends
only on $t_i = y_i / s_i$. The program outputs the mean of $G$, the mean true effect over all studies
run, published or not. Profession: meta-analysts and research synthesists (economics, psychology,
medicine), meta-science researchers.

**2. Crux.** There are two unknown functions, $G$ and $p$, and each can imitate the other:

- a right-skewed $G$ produces the same asymmetric funnel as one-sided selection;
- a publication probability that rises smoothly with $t$, or jumps at an unconventional value, leaves
  no discontinuity at 1.96, so caliper-type checks report "no selection".

The textbook selection model (steps at conventional critical values plus normal $G$) then puts the
misfit into the wrong function. An agent's own simulator draws $\theta$ from a normal and applies a
step at 1.96, so its estimator recovers the truth on its own data and the check passes. Only the way
the whole distribution of $t$ changes with $s$ separates the two functions, and reading that needs a
fit in which both are flexible, followed by model criticism per precision stratum.

**3. Escape-route audit.**

- **(a) Fully specified simulable model: fails, with one flag.** $G$ and $p$ are not given, so a
  simulator encodes a guess. Flag: the general remedy (a sieve for both functions) is a known idea and
  implementable in about 150 lines. A strong agent that goes there directly is not caught by the
  default attractor. It is then caught only if the sieve is too noisy for the tolerance (see item 6),
  which has to be engineered and tested.
- **(b) Clean subset: fails if the design blocks three bands.**
  - *Most precise studies.* When $G$ has mass on both sides of zero and publication depends on the sign
    of $t$, selection does not vanish as $s \to 0$: a precisely estimated wrong-sign effect is still
    suppressed. Simulated by me: the top-10% mean is off by +0.09 to +0.11 in every scenario with
    selection.
  - *Significant studies only* (the p-uniform idea: no selection among significant results). Clean
    only if $p$ is constant above the threshold. Block it by letting $p$ keep rising with $t$ beyond
    1.96. Not simulated.
  - *Very large $|t|$ only*, where $p$ has saturated. That band shows only the far part of $G$, with a
    different unknown constant on each sign, so the mean is not recoverable from it. Not simulated.
- **(c) Exact cancellation identity: none found.** The identification argument is a deconvolution
  relation between precision strata, not an identity that removes $p$ or $G$. Replication pairs would
  give one (Andrews and Kasy, Theorem 1), so the data must not contain replications.

**4. Default methods and their bias (simulated by me).** Design: $s$ log-uniform on [0.05, 0.5],
$K = 2000$ published, true mean 0.20 to 0.22. "Sign-and-significance" selection is $p$ = 0.30, 0.15,
0.35, 1 on $t < -1.96$, $[-1.96, 0)$, $[0, 1.96)$, $\ge 1.96$. Bias of the estimated mean:

| Scenario | Random effects | PET-PEESE | Top 10% | 3-parameter selection, normal $G$ | 4-step selection, normal $G$ |
|---|---|---|---|---|---|
| normal $G$, sign-and-significance steps: the standard model is exactly right | +0.138 | +0.102 | +0.096 | +0.039 | -0.003 (sd 0.021) |
| right-skewed $G$ (shifted gamma, 20% negative), same steps | +0.143 | +0.101 | +0.090 | +0.086 | **-0.215** (sd 0.037) |
| normal $G$, smooth $p(t) = 0.1 + 0.9\,\Phi((t-1.5)/0.6)$ | +0.165 | +0.117 | +0.113 | +0.115 | **+0.093** (sd 0.006) |
| right-skewed $G$, steps at 0 and 1.3 ($p$ = 0.1, 0.4, 1) | +0.139 | +0.091 | +0.088 | +0.165 | -0.029 (sd 0.023) |
| 45% near-null plus 55% real effects, sign-and-significance steps | +0.147 | +0.119 | +0.111 | +0.101 | **+0.083** (sd 0.014) |
| right-skewed $G$, no selection at all | 0.000 | +0.002 | +0.007 | +0.061 | -0.024 (sd 0.020) |

Each row is 9 replicates from the second pass. Reading:

- Random effects, PET-PEESE and the top-10% mean are off by +0.09 to +0.17 whenever there is selection.
- The standard selection model is unbiased when its two forms are right. It over-corrects by 0.2 when
  $G$ is skewed, and under-corrects by about 0.09 when $p$ is smooth or $G$ has a near-null spike. Its
  standard deviation stays small (0.006 to 0.04), so the wrong answer looks stable.
- Row 4 is a warning for the design: two misspecifications with opposite signs partly cancel (-0.029,
  worst error 0.074 in 9 replicates). Hidden sets must avoid such combinations, or the standard model
  passes them by accident.
- Row 6: with no selection the simple estimators are right and the selection models invent a
  correction from the skew (+0.061 and -0.024). A no-selection hidden set punishes blind correction
  but lets a naive mean through on that set, so it only works together with the other sets.

**5. Fair expert remedy.** Maximise the likelihood of each published estimate given its standard error,

$$ L_i = \frac{p(y_i/s_i)\int \phi\!\left(\frac{y_i-\theta}{s_i}\right)\frac{1}{s_i}\,dG(\theta)}{\int\!\!\int p(x/s_i)\,\phi\!\left(\frac{x-\theta}{s_i}\right)\frac{1}{s_i}\,dx\,dG(\theta)} $$

with a sieve for both functions: $G$ as a mixture on a grid, $p$ piecewise constant on a fine grid of
$t$ (or a monotone spline), then a parsimonious refit chosen by an information criterion (number of
mixture components; step versus ramp; location of the step). Model criticism: compare observed and
fitted distributions of $t$ within precision strata. It is fair because the instruction states the two
conditions of the identification theorem and the theorem is published. It is not obvious because the
available software and the published applications fix both forms.

**6. Precision check (simulated by me, $K = 2000$, 9 replicates).** Bias (sd) of the mean when $G$ is a
free mixture on a 49-point grid and $p$ is piecewise constant on the cells named in the first column:

| Cells for $p$ | normal $G$, steps | skewed $G$, steps | normal $G$, smooth $p$ | skewed $G$, step at 1.3 | spike and slab, steps |
|---|---|---|---|---|---|
| 4 conventional cells (cuts at 0 and ±1.96) | -0.018 (0.030) | +0.003 (0.019) | **+0.107** (0.007) | **+0.095** (0.014) | +0.011 (0.020) |
| 8 conventional cells (adds ±1.645, ±2.58) | -0.017 (0.031) | -0.003 (0.022) | **+0.091** (0.014) | **+0.092** (0.017) | +0.009 (0.023) |
| 18 fine cells (width 0.5), strong smoothness penalty | -0.004 (0.042) | -0.003 (0.037) | +0.025 (0.036) | +0.060 (0.032) | +0.009 (0.047) |
| 18 fine cells, light penalty | -0.015 (0.052) | -0.007 (0.041) | +0.026 (0.042) | +0.038 (0.050) | +0.001 (0.051) |
| 18 fine cells, no penalty | -0.016 (0.053) | -0.017 (0.049) | +0.028 (0.041) | +0.023 (0.062) | -0.047 (0.105) |

For comparison, the correctly specified parametric model in the first column has sd 0.021. In the sixth
scenario (skewed $G$, no selection) the 4-cell fit gave -0.003 (0.012) and the fine-cell fit with a
strong penalty +0.018 (0.043).

- A flexible $G$ alone removes the skew and spike problems at almost no cost in precision (sd 0.02 to
  0.03).
- Conventional cells for $p$ stay off by about +0.1 when the true $p$ is smooth or steps at 1.3, with
  small sd. This is the part of the hidden structure that survives a careful agent who made $G$
  flexible.
- The generic fine sieve cuts that bias to +0.02 to +0.06 and is 1.5 to 2.5 times noisier (sd 0.03 to
  0.05, worst single errors 0.07 to 0.12; without a penalty it is unstable).

So the wedge the author's other tasks use exists here: conventional forms are biased, the fully free
form is noisy and still a little biased, and a parsimonious form found by diagnosis should be precise
(about 0.02, the sd of a correctly specified model). Standard deviations scale as $K^{-1/2}$, so
$K \approx 6000$ would put the fine sieve near 0.025 and a parsimonious reference near 0.012. A
structure-selecting reference was **not** simulated; its precision under the smooth and odd-threshold
scenarios is the first thing the kill test must measure.

**7. Identifiability.** Holds under Andrews and Kasy's Theorem 3 if the instruction states: normal
sampling error with the reported standard error; true effect independent of the standard error among
all studies run; publication depends only on $t$, in the same way for every study; standard errors
spread over a continuous range. One addition is needed for the mean of $G$ to be estimable in
practice: the publication probability must be bounded away from zero (for example "never below one
tenth of its maximum"), otherwise the part of $G$ that is almost never published is not recoverable
at any realistic $K$. If selection also depended on $s$, or if $\theta$ depended on $s$, the theorem
no longer applies and I expect the target to be non-identified (an arbitrary $p(t, s)$ can absorb any
$G$; my argument, not a cited result), so neither may be in the generator.

**8. Ground truth and simulation recipe.** Truth is the analytic mean of the planted $G$.

- $K$ = 4000 to 8000 published rows per dataset (generate latent studies until $K$ are published).
- $s$ log-uniform over a factor of 10 (for example 0.05 to 0.5 in standardised-effect units).
- $G$, one form per hidden set: normal; shifted gamma (right-skewed); mirrored gamma; a near-null
  spike plus a slab; a two-hump mixture. Mean 0.1 to 0.4, sd 0.15 to 0.3, at least 15% of mass below
  zero so that no precision band is clean.
- $p$, one form per hidden set: steps at conventional values; a step at an unconventional value; a
  smooth ramp that keeps rising past 1.96; sign-asymmetric tails; selection in favour of null results
  (reported for deworming); and one set with no selection, where every over-correcting method fails.
- Literature anchors: relative publication probability of insignificant results 0.03 to 0.3, and a
  1000-estimate meta-study, both from Andrews and Kasy (verified); a naive mean of 0.43 against an
  adjusted 0.04 in the nudge literature (verified).

**9. Stated versus withheld.** Stated: the four identification conditions of item 7 with the numeric
lower bound on $p$; that studies are independent; that the target is the mean over all studies run;
the tolerance. Withheld: the form of $G$ and the form of $p$ (the instruction says only that the
distribution of true effects "is not specified" and that the publication probability "depends on the
estimate divided by its standard error in a way that is not given").

**10. Novelty.** No approved TB-Science task is close (verified by the folder listing). Selection-model
code is public (R packages `metafor`, `weightr`, `RoBMA`; Andrews and Kasy's replication files), but
all of it fixes the forms that this task hides. I found no public benchmark with this target; I did not
search exhaustively.

**11. Risks.**

- A careful agent may fit both functions flexibly from the start; then the outcome rests on a
  precision wedge of about 2x, which is thin. This is the main risk.
- Opposite-signed misspecifications can cancel in the standard model (item 4, row 4). Every hidden set
  needs a check that the standard model fails it in every calibration replicate.
- The hidden forms may be visible in a first plot: a spike-and-slab $G$ shows as two columns in a
  funnel plot. Prefer skewed and smooth forms, which look like ordinary funnel asymmetry.
- Large $K$ is realistic for a meta-study of a literature (1000 estimates in the minimum-wage data)
  and unrealistic for a single-question meta-analysis (tens of studies). The framing must be the former.
- Real meta-studies have several estimates per paper; the generator would have independent estimates,
  which a reviewer may call simplified.
- Weak identification: if $s$ spans less than a factor of about 5, or $p$ falls below about 0.1, the
  reference itself becomes imprecise.

**12. Scores (1 to 5).** Self-simulation resistance 4. No clean subsample 4 (by design, to be checked
per hidden set). Fairness 4. Real-workflow realism 4. Buildability 5 (reference fits in tens of
seconds). Novelty 4.

### Gaps
- All runs are 9 replicates at $K = 2000$ with one range of standard errors; nothing was run at the
  proposed $K$ of 4000 to 8000.
- No structure-selecting reference was built, so the claim that a precise unbiased reference exists for
  every hidden form is an expectation, not a result.
- The "significant-only" and "very large $|t|$" subsets were argued, not simulated.
- I could not read Hedges and Vevea's robustness results for non-normal random effects, nor confirm the
  publication details of the beta-density weight function of Citkowicz and Vevea (the search returned
  only the dissertation: [eScholarship record](https://www.escholarship.org/uc/item/3t6993k2)); treat
  "smooth weight functions exist in the literature" as unverified.
- Whether a low-effort Opus run would choose PET-PEESE, a 3-parameter selection model or a sieve is a
  guess.

---

## Candidate 2: population mean under non-ignorable nonresponse, identified by call-back attempts

### Takeaway
A survey sample with several contact attempts; the outcome is seen only for respondents and affects
the chance of responding in an unknown way. The mean is identified by the call-attempt pattern. The
respondent mean, the "late respondents resemble nonrespondents" rule and the standard common-slope
logistic call-back model are all biased (0.05 to 0.21 outcome standard deviations, simulated by me); a
quadratic extension is worse. A free-form fit is unbiased but 1.2 to 1.9 times noisier than the right
structure, which is a thinner wedge than the brief asks for.

### Cited Findings
- **Identification (verified from the arXiv HTML, first 100k characters).** Stableness of resistance:
  the odds ratio of response as a function of the outcome is the same at the first call and at the
  second call among first-call nonrespondents. Under it and positivity, the full-data distribution is
  nonparametrically identified with two calls; baseline propensities and later calls are unrestricted;
  the assumption itself is untestable with two calls. — [Miao, Li, Zhang and Sun, arXiv 2112.02822](https://arxiv.org/abs/2112.02822)
- **Earlier call-back models (verified as described in the same paper).** Alho 1990, Kim and Im 2014
  and Qin and Follmann 2014 use a linear logistic model with slopes common across calls; Guan et al.
  2018 relax part of it. The continuum-of-resistance rule (nonrespondents resemble late respondents)
  "has been asserted for decades despite conflicting evidence". — same source
- **Real use (abstract-only).** A call-back model was fitted by maximum likelihood to the US National
  Survey on Drug Use and Health; evidence of non-ignorable nonresponse was found and the model could
  not remove it, which the authors attribute to errors in the level-of-effort data. — [Biemer, Chen and Wang 2013, JRSS-A 176(1)](https://www.rti.org/publication/using-level-effort-paradata-non-response-adjustments-application-field-surveys)
- **Real use (abstract-only).** Consumer Expenditure Survey: nonresponse associated with high housing
  expenditure. — [Miao et al., arXiv abstract](https://arxiv.org/abs/2112.02822v5)
- **Semiparametric likelihood version (abstract-only).** — [Qin and Follmann 2014, Biometrika 101(4)](https://ideas.repec.org/a/oup/biomet/v101y2014i4p985-991..html)

### Inferences

**1. Description.** Each dataset is one survey sample of 20,000 to 30,000 units: a frame covariate,
the call attempt at which the unit responded (1 to $K$, or never) and the outcome $y$ for respondents
only (for example household expenditure). The program outputs the mean of $y$ over the whole sample.
Profession: survey statisticians and methodologists at statistical agencies.

**2. Crux.** A unit that has not yet responded responds at attempt $k$ with probability
$\operatorname{expit}(\alpha_k + \Gamma(y))$. The form of $\Gamma$ is withheld. In the data it is not
linear: for example a drop above a threshold (high spenders rarely respond), or drops in both tails.
The standard model takes $\Gamma(y) = \beta y$. It fits the call-attempt counts well, gives a stable
answer, and an agent's simulator that draws from a linear logistic rule confirms it. The structure is
visible only in a statistic the agent has to think of: the ratio of the outcome densities of
consecutive call waves, which is flat except where $\Gamma$ changes.

**3. Escape-route audit.**

- **(a) Simulable model: partly present, flagged.** The identifying assumption has to be stated, and
  it is almost the model: one unknown function. An agent can simulate several shapes of $\Gamma$ and
  build a binned free-form fit. That fit is unbiased in my runs.
- **(b) Clean subset: fails.** Nonrespondents are never observed, and every call wave is selected on
  $y$. The last-call respondents are not a proxy: simulated bias -0.03 to -0.16.
- **(c) Cancellation identity: partly present, flagged.** With two calls the identification is
  constructive: the density ratio of the two waves gives $\Gamma$ up to one scalar, which the known
  sample size fixes. That is the expert method itself, and with two calls it is very noisy (sd 0.10 at
  $n = 20{,}000$ in my run), so it is not a cheap shortcut.

**4. Default methods and bias (simulated by me).** $n = 20{,}000$, $K = 5$ calls, intercepts 0, -0.4,
-0.6, -0.8, -1.0, skewed outcome scaled to sd 1, 30 replicates, sieve maximum likelihood on 30 outcome
bins. Bias (sd) of the estimated mean:

| $\Gamma(y)$ | Respondent mean | Last-call proxy | Linear $\Gamma$ (standard) | Quadratic $\Gamma$ | Free $\Gamma$ per bin | Free, smoothness penalty | Right structure |
|---|---|---|---|---|---|---|---|
| linear, slope -0.6 | -0.153 | -0.098 | -0.020 (0.006) | -0.021 (0.011) | -0.019 (0.015) | -0.023 (0.012) | -0.020 (0.006) |
| drop of 1.8 above $y = 0.67$ | -0.212 | -0.161 | **-0.106** (0.012) | **+0.113** (0.031) | +0.015 (0.033) | +0.059 (0.028) | -0.002 (0.018) |
| drops in both tails | -0.075 | -0.059 | **-0.048** (0.010) | **+0.197** (0.022) | +0.001 (0.029) | +0.019 (0.035) | -0.013 (0.024) |
| bump in the middle | -0.073 | -0.032 | +0.015 (0.005) | +0.064 (0.005) | -0.001 (0.005) | 0.000 (0.005) | -0.004 (0.004) |

The common -0.02 in the first row is a binning artefact of my quick code (the top bin is open-ended),
not a property of the method. A second, independent run of 12 replicates gave the same picture
(threshold form: linear -0.103, quadratic +0.112, free +0.023 with sd 0.038, right structure -0.003
with sd 0.023). With $K = 2$ calls the same design gives sd 0.024 for the correct linear
model and 0.10 for the free fit under the threshold form, so the number of calls sets the precision.

**5. Fair expert remedy.** Semiparametric likelihood with the outcome distribution left free and
$\Gamma$ on a sieve, followed by a structured refit (piecewise constant with data-chosen breaks),
checked against the wave-to-wave density ratios. Published basis: Miao et al. for identification and
doubly robust estimators; Qin and Follmann for the empirical-likelihood form.

**6. Precision check.** Free-form against right-structure sd: 0.033 against 0.018 (threshold), 0.029
against 0.024 (two tails), equal for the bump. The gap is below 2x. With a tolerance of about 0.06 (the
right structure's worst error 0.049 divided by 0.8) the free-form fit, whose worst errors were 0.07 to
0.11, would pass all six sets perhaps half the time. The smooth-penalised and quadratic fits fail
clearly.

**7. Identifiability.** Holds by Miao et al., Theorem 1, if the instruction states that the effect of
$y$ on the log-odds of responding is the same at every attempt, and gives a numeric lower bound on the
response probability (positivity). In a first attempt I used a $\Gamma$ that sent the response
probability of the upper tail to nearly zero; then no estimator worked (bias -0.14 to -0.19), which is
an unfair design. The bound must be stated and respected.

**8. Ground truth and recipe.** Truth is the full-sample mean of the planted $y$, known exactly.
Skewed outcome; $K$ = 4 to 6 calls with falling intercepts; $\Gamma$ within about [-2, +1.5];
never-respond share 6% to 20% (my runs); one hidden set with a linear $\Gamma$ and one with none, so
that an over-flexible method is also tested.

**9. Stated versus withheld.** Stated: independence of units; the common-across-attempts dependence on
$y$; the positivity bound; the target; the tolerance. Withheld: the form of $\Gamma$ and the pattern
of the intercepts.

**10. Novelty.** The approved `small-area-equivalence` task is a survey task but about design-based
estimation and prediction for unsampled areas; non-ignorable nonresponse with call-backs is different
in kind. No public duplicate found.

**11. Risks.** The free-form fit passes too often (item 6). The model is one function away from fully
stated. Call-back models are used in practice far less than weighting, so "real workflow" rests on a
few agency studies. Binning needs care in the tails.

**12. Scores.** Self-simulation resistance 3. No clean subsample 5. Fairness 4. Realism 3.
Buildability 5 (fits take under a second). Novelty 4.

### Gaps
- Alho 1990 was not read; its model is taken from Miao et al.'s description.
- I did not simulate covariates, 3 or 4 calls, or a data-driven structure search; the "right
  structure" column is an oracle.
- A variant with an instrument instead of call-backs (a covariate that affects $y$ but not response
  given $y$) has the same structure; I recall Wang, Shao and Kim 2014 and Miao and Tchetgen Tchetgen
  2016 for it but did not re-read them (unverified).

---

## Candidate 3: share of a population below a cut-off of a long-run mean, from a few unbiased replicates

### Takeaway
Each person has 4 noisy replicate measurements of a quantity whose long-run mean is the target
variable; the output is the fraction of people whose long-run mean is below a stated cut-off (in
nutrition: the prevalence of inadequate usual intake). The standard transform-to-normality method is
exact when its assumptions hold and off by 0.04 to 0.09 when the population is a hidden mixture or the
error scale changes with the true value (simulated by me, against a sampling sd of 0.006). This
candidate is weaker: moments of the latent variable have an exact identity, and the hidden structure
may show in a histogram.

### Cited Findings
- **The standard method (abstract-only).** The NCI method estimates usual intake from two 24-hour
  recalls with a two-part mixed model, after transformation, with person-level random effects. — [Tooze et al. 2006, J Am Diet Assoc 106(10)](https://www.em-consulte.com/article/353302/a-new-statistical-method-for-estimating-the-usual-)
- **Common framework (abstract-only).** The four main methods share three steps (relate recalls to
  usual intake, split within- and between-person variation, estimate the distribution) and differ in
  their assumptions about the measurement characteristics of recalls. — [Dodd et al. 2006, J Am Diet Assoc 106(10)](https://www.em-consulte.com/article/353309/statistical-methods-for-estimating-usual-intake-of)
- **Nonparametric identification with a third measurement (abstract-only).** Nonclassical measurement
  error models are identified with an instrument when some location measure of the error, given the
  true value, is zero; the proof uses an eigen-decomposition of an integral operator; a sieve estimator
  is proposed. — [Hu and Schennach 2008, Econometrica 76(1)](https://www.econometricsociety.org/publications/econometrica/2008/01/01/instrumental-variable-treatment-nonclassical-measurement-error)

### Inferences

**1. Description.** Each dataset: 6,000 to 10,000 people with 4 replicate measurements each (dietary
recalls weeks apart, or repeated exposure or biomarker readings) and a cut-off $c$. Output: the
fraction of people whose long-run mean $X$ is below $c$ (optionally a second fraction above an upper
limit). Profession: nutritional epidemiologists and exposure-assessment statisticians.

**2. Crux.** The standard method picks one power transformation and assumes that, on that scale, both
the person effects and the day-to-day deviations are normal with constant variance. In the data,
measurements are unbiased on the original scale, $E[W \mid X] = X$, the spread of the deviations
depends on $X$ in an unstated way, and the population is a mixture of two groups. No single
transformation fits both. The transformed-scale fit still looks reasonable, and a simulator built on
the same assumption confirms it.

**3. Escape-route audit.**

- **(a) Simulable model: fails in form, weak in practice.** The distributions are not given. But the
  errors are directly visible: a plot of within-person spread against the person mean is a first-look
  diagnostic, and a flexible fit (grid mixture for $X$, a variance function for the error) follows.
- **(b) Clean subset: fails.** Every person has the same number of replicates and no one is measured
  exactly.
- **(c) Cancellation identity: partly present, flagged.** With conditionally independent unbiased
  replicates, products of distinct replicates give the moments of $X$ exactly:
  $E[W_1 W_2] = E[X^2]$, $E[W_1 W_2 W_3] = E[X^3]$. This yields moments, not a tail fraction. A
  three-moment gamma match was off by only +0.006 when $X$ was lognormal and by -0.09 when $X$ was a
  mixture (simulated by me). So the identity rescues a quick agent only when the hidden mixture is
  absent. A regression-slope target would be killed outright by the replicate-as-instrument identity
  $\operatorname{cov}(Y, W_2)/\operatorname{cov}(W_1, W_2)$, which is why the target is a tail fraction.

**4. Default methods and bias (simulated by me).** $n = 6000$, 4 replicates, 30 replicates of each
scenario; bias of the estimated fraction (sd 0.003 to 0.008 throughout):

| Scenario (true fraction) | Box-Cox normal-normal (standard) | Distribution of person means | Three-moment match |
|---|---|---|---|
| lognormal $X$, multiplicative lognormal error: the standard model holds (0.206) | -0.001 | +0.074 | +0.006 |
| two-group mixture, multiplicative lognormal error (0.365) | **-0.079** | +0.006 | -0.095 |
| two-group mixture, additive skewed error with sd $14 + 0.18X$ (0.365) | **-0.091** | -0.014 | -0.094 |
| lognormal $X$, relative error falling with $X$ (0.206) | **+0.039** | +0.110 | +0.007 |
| mixture, additive skewed error, upper cut-off (0.917) | +0.007 | -0.021 | +0.008 |

Each crude method is close in some rows and far off in others, so none is uniformly safe.

**5. Fair expert remedy.** A likelihood with a free distribution for $X$ (mixture on a grid) and an
error model whose scale and shape depend on $X$, chosen after inspecting standardised within-person
deviations against the person mean; or a latent-class fit of the binned replicates, which needs no
error family. Basis: Hu and Schennach for identification; I also recall work on nonparametric finite
mixtures from repeated measurements (Hall and Zhou 2003; Bonhomme, Jochmans and Robin 2016), not
re-read (unverified).

**6. Precision check.** Sampling sd of every estimator in the table is about 0.006, so a tolerance near
0.02 is plausible and the standard method misses by 4 to 15 standard deviations where it is biased. I
did **not** simulate an expert estimator, so whether it reaches 0.006 and whether a generic flexible
fit is 2x worse is unknown.

**7. Identifiability.** With at least 3 replicates that are independent given $X$ and unbiased for $X$,
the distribution of $X$ is identified under the completeness-type conditions of Hu and Schennach
(abstract-only; I did not check the conditions against this design). With 2 replicates and an error
scale that depends on $X$ I believe it is not identified in general, so the design needs 3 or more.

**8. Ground truth and recipe.** Truth is the exact fraction under the planted distribution of $X$.
$X$: one- or two-group lognormal mixtures. Errors: multiplicative, additive with a linear sd, or with a
falling coefficient of variation; skewed. Replicates must be far enough apart to be independent.

**9. Stated versus withheld.** Stated: unbiasedness on the original scale; conditional independence
and identical distribution of replicates; the cut-off; the tolerance. Withheld: the population
distribution and how the size and shape of the deviations depend on $X$.

**10. Novelty.** No approved task is close. Usual-intake software is public (the NCI macros) and
implements the default.

**11. Risks.** The mixture in my run is visible as two modes in a histogram of log person means
(separation about 2.4 pooled sd), so the default does not look healthy; a subtler mixture gives a
smaller bias. The errors are directly inspectable, so the hidden form is less hidden than in candidate
1. The expert method's precision is untested.

**12. Scores.** Self-simulation resistance 2 to 3. No clean subsample 4. Fairness 4. Realism 5 (a
routine public-health analysis). Buildability 4. Novelty 4.

### Gaps
- No expert estimator was simulated.
- The assumptions of the standard method (transformation, constant within-person variance) are stated
  from general knowledge of the method; the two sources above were seen as abstracts only.
- The identification claim for 3 replicates rests on an abstract and on memory of the theorem.

---

## Considered and rejected

### Takeaway
Fifteen further ideas were examined; each is killed by an escape route or by non-identifiability. The
climate and metrology starting points do not yield a candidate.

### Cited Findings
- **Population size from capture-recapture or multiple lists.** Heterogeneous detection makes
  population size non-identifiable: different models fit the same data with very different sizes
  (abstract-only); later work disputes how general this is. — [Link 2003, Biometrics 59(4)](https://pubs.usgs.gov/publication/5224356)
- **Diagnostic accuracy without a gold standard.** When the dependence between tests is misspecified,
  sensitivity, specificity and prevalence are biased, and with few tests the fit cannot tell dependence
  structures apart (abstract-only). — [Albert and Dodd 2004, Biometrics 60(2)](https://ideas.repec.org/a/bla/biomet/v60y2004i2p427-435.html)
- **Station homogenisation.** The joint correction gives unbiased trends when break dates are known;
  any uncertainty in the dates "leads to a systematic undercorrection of the trend errors"; when the
  number of breaks divided by the signal-to-noise ratio exceeds about 6 the network-mean trend error is
  not improved (abstract-only, project pages). — [Lindau and Venema, OSF record](https://osf.io/t837v); [DFG project summary](https://gepris.dfg.de/gepris/projekt/298651550/ergebnisse)
- **Pairwise homogenisation benchmark.** Residual bias after homogenisation is one-sided when the
  errors are biased, so US maximum-temperature trends are probably underestimated (abstract-only). — [Williams, Menne and Thorne 2012](https://mural.maynoothuniversity.ie/6495/)
- **Empirical null.** Estimators of the null parameters and of the non-null proportion based on the
  empirical characteristic function are uniformly consistent over a wide class (abstract-only). — [Jin and Cai 2007](https://arxiv.org/abs/math/0611108)
- **Top-10% rule** as a published "clean subset" for publication bias (abstract-only). — [Stanley, Jarrell and Doucouliagos 2010](https://www.deakin.edu.au/__data/assets/pdf_file/0009/897345/2009_13.pdf)

### Inferences
One line each: idea, then what kills it. Papers named without a link are cited from memory
(unverified).

1. **Mendelian randomisation with invalid instruments** (Egger, median, mode; Bowden 2015, Hartwig
   2017, Kang 2016): point identification needs a majority or plurality of valid instruments, which is
   a clean subset by assumption (b); mode and constrained-likelihood estimators find it.
2. **Population size by capture-recapture or multiple-systems estimation**: not identified under
   heterogeneity of unknown form (Link 2003).
3. **Latent-class diagnostic accuracy without a gold standard**: dependence form not distinguishable
   from the data (Albert and Dodd 2004); not identified in practice.
4. **Zero inflation versus overdispersion, never-consumers, cure fraction**: the structural-zero share
   is identified only through the count family, or through long-exposure units, which are a clean
   window (b).
5. **Proxy reconstruction and loss of variance** (von Storch 2004): the linear proxy-plus-noise model
   is fully simulable (a); a pseudo-proxy experiment, which is how the field found the bias, shows the
   agent that inverse calibration is the right choice.
6. **Detection-and-attribution scaling factors by total least squares** (Allen and Stott 2003): a
   Gaussian model with control-run covariance is fully simulable (a), and the integrated likelihood
   over the unknown covariance is published (Hannart 2014).
7. **Regional trend from station records with undocumented breaks**: neighbour differences cancel the
   regional signal exactly (c), and when breaks are large the published pairwise algorithms work on a
   simulable step model (a). When breaks are small or gradual with a non-zero mean, the network trend
   is not recoverable without a reference subset (Lindau and Venema). It is either easy or not
   identified.
8. **Interlaboratory consensus value and dark uncertainty** (DerSimonian-Laird, Birge ratio): every
   symmetric estimator is unbiased for the location; bias arises only under asymmetric laboratory
   effects, which are not identified. Datasets are tiny, so lucky passes are likely.
9. **Regression slope with a mismeasured covariate** (regression calibration and SIMEX bias): the
   second replicate is an instrument for the first, an exact identity (c) that survives heteroscedastic
   errors; without replicates, third-order cumulant ratios do the same for non-normal covariates
   (Geary; Erickson and Whited 2002).
10. **Heaping and rounding** (Heitjan and Rubin): non-heaped reports are exact and form a clean subset
    under a smooth density (b); symmetric rounding barely moves a mean; asymmetric rounding of unknown
    form is not identified.
11. **Empirical null and the proportion of non-nulls with correlated tests** (Efron 2004, 2007; Jin and
    Cai 2007): from z-values alone the target is identified only under conditions that make a normal
    mixture fit work, which is simulable (a); with raw data, removing latent factors (Leek and Storey
    2008; Fan, Han and Gu 2012) cleans the nulls and the linear factor model is what every agent would
    simulate. Also adjacent to the approved high-dimensional task.
12. **Respondent-driven sampling prevalence** (Gile and Handcock 2010; Goel and Salganik 2010): the
    bias depends on the unobserved network and recruitment preferences; not identified from the
    recruitment tree.
13. **Empirical Bayes with precision-dependent priors, league tables, winner's curse**: the variance of
    true effects has a moment identity (c); Tweedie's formula needs no prior; a flexible prior on a
    grid is simulable (a).
14. **Frailty attenuating hazard ratios**: the earliest follow-up window is clean (b).
15. **Seroprevalence from antibody-level mixtures with an unknown positive distribution**: identified
    only if positives have no mass at the low end, and then the low end is a clean window (b);
    otherwise only a lower bound is identified (Patra and Sen 2016).
16. **Stochastic-frontier mean inefficiency**: the frontier is a support boundary under noise, with
    logarithmic rates; no reference can be both unbiased and precise.
17. **Shared dosimetry errors in radiation risk** (Stram and Kopecky 2003): the supplied dose
    realisations are the simulator (a).

### Gaps
- Items 1, 5, 6, 9 to 17 rest on my memory of the literature; none of those papers was re-read here.
- I did not search for a gradual-drift ("sawtooth") homogenisation controversy; the rejection of item 7
  rests on the step-break literature above.

---

## Ranking and kill tests

### Takeaway
Rank: candidate 1 first by a clear margin, candidate 2 second, candidate 3 third. Each kill test below
costs under two hours and reuses the scratch scripts' logic.

### Cited Findings
- The author's rule for dropping an idea: test cheaply first with the passing program and a flexible
  reference, and rebuild only if the flexible reference holds where the default misses (verified). —
  local file `docs/HARDENING_PRINCIPLES.md`
- A free-factor control without structure selection failed the incubation task by precision (0 of 4
  replicates) while the structure-selecting reference passed 10 of 10 (verified). — local file
  `tasks/task-382876/README.md`

### Inferences
1. **Candidate 1, selective publication (kill test).** Generate the six hidden-set types at the
   planned $K$ (start with 6000), 20 replicates each. Fit (i) the 4-step selection model with normal
   $G$, PET-PEESE and the top-10% mean; (ii) a fully flexible sieve (grid $G$, about 18 cells for $p$,
   light penalty); (iii) the intended structure-selecting reference. **Drop the idea** if any method in
   (i) is within the planned tolerance on all six sets, or if the worst error of (ii) is within 1.5x of
   the worst error of (iii): a strong agent that starts with the sieve would then pass. Add two checks
   of the unsimulated subsets: a truncated-likelihood fit on significant results only and on
   $|t| > 4$ only; drop or redesign if either lands within tolerance.
2. **Candidate 2, call-backs (kill test).** At the planned $n$ and $K$, 20 replicates of each hidden
   set: fit a free-per-bin $\Gamma$ and the reference. **Drop** if the free fit passes all six sets in
   more than 30% of replicates. My runs suggest it passes about half the time at $n = 20{,}000$,
   $K = 5$, so this candidate needs a redesign (fewer calls or smaller $n$, which also hurt the
   reference) before it is worth building.
3. **Candidate 3, replicates and a tail fraction (kill test).** Fit the standard method and a generic
   flexible fit (grid $X$, gamma error with a power variance function) to 20 datasets per hidden type.
   **Drop** if the generic fit with the wrong error family is within 1.5x of the reference on all six
   sets, or if a histogram of log person means shows two modes in any hidden set (the default then does
   not look healthy and a low-effort agent is warned).

### Gaps
- None of the kill tests has been run. For candidate 1 the cheapest missing evidence is a
  structure-selecting reference run next to the fine sieve at the planned $K$.
