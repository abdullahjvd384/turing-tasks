# Survival analysis, biostatistics and statistical epidemiology: candidate tasks where the textbook estimator is self-consistently wrong

Scope: 4 worked candidates (12-item template of `00_request_brief.md`), a rejected list, and answers to the six key questions. Researcher: one agent, 2026-10-13.

**Bottom line.** No candidate in this subfield clearly passes everything. One (C1, illness-death with interval-censored onset and a hidden form of post-onset mortality) passes all three escape-route audits, but it has two soft spots that I measured: a generically flexible duration model is as accurate as a structured one (so the difficulty is "leave the Markov class and implement it", not a precision wall), and the correct method is 1.2-1.5x *noisier* than the two wrong defaults, whose biases have opposite signs on some forms. The other three are documented controversies with a self-consistently wrong default, but my prototypes found the escape for each: C2 dies on an exact conditioning identity at no precision cost, C3 has a clean window that costs a factor 1.2 in SD, and in C4 the nuisance process is observed, so an honest specification search finds it. They are written up with their numbers so that nobody builds them as drafted.

**Tags.** *verified* = I read the source text; *abstract-only* = I saw only the abstract or a bibliographic record through search; *unverified* = from memory or a secondary citation, not checked. **"Simulated by me"** = numbers from my own quick numpy/scipy prototypes (few replicates, simplified designs; treat as order-of-magnitude). Scripts are in the session scratchpad only: `C:\Users\abdul\AppData\Local\Temp\claude\c--Users-abdul-OneDrive-Desktop-TB-tasks\451fff9d-8e1a-4dd6-b340-478c6940050e\scratchpad\survepi\` (`sim_illdeath.py`, `sim_prevcohort.py`, `sim_sccs.py`, `sim_ipcw.py`).

---

## Q0. Which candidate ideas survive the three-way escape audit (simulable model / clean subset / exact cancellation)?

### Takeaway
One survives the three audits with caveats (C1). Three do not survive as drafted (C2, C3, C4); each is kept below as "closest, with the weakness measured". No idea in this subfield gave both a hidden form *and* a 2x precision advantage over every robust-but-crude method.

### Cited Findings

Literature behind C1 (illness-death, interval-censored onset):
- Estimating the healthy-to-ill intensity by ordinary survival analysis (death treated as censoring) is biased downwards when illness is seen only at visits and subjects can fall ill and die between visits; the paper fits an illness-death model by penalised likelihood to PAQUID dementia data. *abstract-only* — [Joly, Commenges, Helmer, Letenneur 2002, Biostatistics 3:433](https://www.hal.inserm.fr/inserm-00182448)
- The "standard approach" right-censors disease onset at the last visit seen disease-free, "which may induce an underestimation of the disease incidence"; an illness-death model for interval-censored data is proposed as more accurate (Leffondré, Touraine, Helmer, Joly 2013, Int J Epidemiol). *abstract-only, seen through a profile page and citing papers; DOI not confirmed* — [author listing](https://independent.academia.edu/PJoly), cited in [arXiv 2504.19726](https://arxiv.org/pdf/2504.19726)
- The standard software fits the three intensities of an illness-death model with Weibull or M-spline baselines to interval-censored illness and exact death times; it is a Markov-type model on the age scale (my reading of the description: intensities are functions of time only). *abstract-only* — [Touraine, Gerds, Joly 2017, J Stat Softw 79(7), SmoothHazard](https://www.jstatsoft.org/article/view/v079i07)
- The choice between a Markov and two semi-Markov illness-death models for dementia from coarsened observations is a published model-selection problem, handled by likelihood cross-validation. *abstract-only; I could not read which model won* — [Commenges, Joly, Gégout-Petit, Liquet 2007, Scand J Stat 34:33](https://ideas.repec.org/a/bla/scjsta/v34y2007i2p432-450.html), [HAL record](https://hal.archives-ouvertes.fr/hal-00194266)
- A real controversy rests on this bias: the reported decline of dementia incidence in the Framingham Heart Study "can at least partially be attributed" to missing disease information due to death; a multi-state reanalysis was published. *abstract-only / project summary* — [Binder, Balmford, Schumacher 2019, Eur J Epidemiol 34:1075 (cited in DFG summary)](https://karten.dfg.de/gepris/projekt/220403157/ergebnisse); a 2026 preprint reports no decline across birth cohorts under the multi-state model — [arXiv 2602.08414](https://arxiv.org/pdf/2602.08414) (*abstract-only, not peer reviewed*)
- Informative loss to follow-up in the same data structure has its own model (semi-competing risks, MRC CFAS). *abstract-only* — [Barrett, Siannis, Farewell 2011, PMC3443364](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3443364/)
- Dementia incidence rises about exponentially to age 90 "with no sign of levelling off" (23 studies). *abstract-only* — [Jorm & Jolley 1998](https://researchportalplus.anu.edu.au/en/publications/the-incidence-of-dementia-a-meta-analysis/); incidence at 65-90 "has been reported to double every 5 years", 2.3% / 4.6% / 8.5% per year at 75-79 / 80-84 / 85-89 in one community study, doubling time 5.5 years in the 90+ Study. *secondary, read only through a search summary; which of the listed pages carries each number was not confirmed* — [review, PMC2919692](https://pmc.ncbi.nlm.nih.gov/articles/PMC2919692)

Literature behind C2 (prevalent cohort, length bias):
- Unadjusted median survival after dementia onset 6.6 years; adjusted for length bias 3.3 years (95% CI 2.7-4.0), 821 prevalent cases of the Canadian Study of Health and Aging followed 5 years. *abstract-only* — [Wolfson et al. 2001, NEJM](https://jhanley.biostat.mcgill.ca/bios601/Applications/wolfson_alzheimer.pdf); a later reanalysis reports 3.6 years with the left-truncation product-limit estimator. *abstract-only* — [PMC3758493](https://pmc.ncbi.nlm.nih.gov/articles/PMC3758493)
- When incidence is stationary it is more efficient to use that structure (unconditional NPMLE) than to condition on the truncation times. *abstract-only* — [Asgharian & Wolfson 2005, Ann Stat](https://projecteuclid.org/journals/annals-of-statistics/volume-33/issue-5/Asymptotic-behavior-of-the-unconditional-NPMLE-of-the-length-biased/10.1214/009053605000000372.full); original estimator [Asgharian, M'Lan, Wolfson 2002, JASA 97:201](https://ideas.repec.org/a/bes/jnlasa/v97y2002mmarchp201-209.html) (*title only*)
- The conditional NPMLE for cross-sectional (left-truncated) survival data: [Wang 1991, JASA](https://doi.org/10.1080/01621459.1991.10475011) (*title only*).
- A parametric truncation family between the two extremes: both proposed estimators beat Wang's NPMLE in integrated MSE when the family is close to the truth, the full likelihood beats the conditional one, and in an Alzheimer's application **the uniform truncation distribution (stationarity) was rejected**. *abstract-only* — [Heuchenne, de Uña-Álvarez, Laurent 2020, Biometrika 107:449](https://ideas.repec.org/a/oup/biomet/v107y2020i2p449-465..html)
- A formal test of stationarity exists. *title only* — [Addona & Wolfson 2006, Lifetime Data Anal (publication list)](https://portal.mardi4nfdi.de/wiki/David_B._Wolfson)
- Under stationarity the survival function equals the backward-recurrence density ratio, $ S_0(x) = f_0(x)/f_0(0) $ (the "current duration" identity). *abstract-only; the search summary printed the formula without the division sign, the ratio is my reading* — [Chan, Ling, Yam 2023, Electron J Stat](https://doi.org/10.1214/23-EJS2163)

Literature behind C3 (self-controlled case series):
- Standard SCCS assumes events do not influence later exposures; a method with unbiased estimating equations and a pseudo-likelihood handles "censored, perturbed, or curtailed post-event exposures", for transient point exposures and rare non-recurrent events; asymptotic efficiency is studied in special cases. *abstract-only* — [Farrington, Whitaker, Hocine 2009, Biostatistics 10:3](https://oro.open.ac.uk/12897)
- Standard SCCS estimates are biased when events shorten the observation period (event-dependent observation periods). *abstract-only* — [Farrington et al. 2011, JASA](https://oro.open.ac.uk/28783)
- Simple tests and plots for both assumptions (event-dependent exposure, event-dependent observation) based on the standard model. *abstract-only* — [Whitaker, Ghebremichael-Weldeselassie, Douglas, Smeeth, Farrington 2018, Stat Med 37:643](https://wrap.warwick.ac.uk/102012)

Literature behind C4 (dependent censoring with a recorded marker):
- IPCW Kaplan-Meier, Cox and log-rank procedures that adjust for dependent censoring with time-dependent prognostic factors (ACTG trial). *bibliographic record + secondary description* — [Robins & Finkelstein 2000, Biometrics 56:779](https://ideas.repec.org/r/bla/biomet/v56y2000i3p779-788.html)
- IPCW for recurrent events: consistent under informative censoring "if the censoring mechanism is estimated consistently"; ad hoc estimators shown biased by simulation. *abstract-only* — [Miloslavsky, Keleş, van der Laan, Butler 2004, JRSS-B 66:239](https://ideas.repec.org/a/bla/jorssb/v66y2004i1p239-257.html)
- IPCW can break down under strong selection even when predictors of censoring are measured (MACS data). *abstract-only* — [Howe, Cole, Chmiel, Muñoz 2011, Am J Epidemiol 173:569](https://pmc.ncbi.nlm.nih.gov/articles/PMC3105434)
- Marginal mean of recurrent events with a terminal event. *bibliographic record + software documentation* — [Ghosh & Lin 2000, Biometrics 56:554, as implemented in `mets`](https://www.rdocumentation.org/packages/mets/versions/1.3.12/topics/recurrent_marginal)

Literature behind the rejected ideas:
- Any dependent competing-risks model has an independent model with the same observable crude survival functions. *abstract-only* — [Tsiatis 1975, PNAS 72:20](https://pmc.ncbi.nlm.nih.gov/articles/PMC432231)
- With heterogeneous detection, "reasonable" heterogeneity models fit capture-recapture data equally well and imply very different population sizes, even with very large samples. *abstract-only* — [Link 2003, Biometrics 59:1123](https://pubs.usgs.gov/publication/5224356); the model's validity was questioned on that basis — [Holzmann, Munk, Zucchini 2006](https://www.mathematik.uni-marburg.de/~stochastik/publikationen/holzmann/19.pdf)
- Depletion-of-susceptibles bias in vaccine-effectiveness-over-time estimates: larger for leaky vaccines with lower baseline effectiveness; the proposed remedy is to exclude or adjust for prior infection identified by serology. *abstract-only* — [Kahn, Schrag, Verani, Lipsitch 2022, Am J Epidemiol](https://pmc.ncbi.nlm.nih.gov/articles/PMC8807238)
- Forward-looking serial intervals link $ r $ to $ R $ correctly; backward and intrinsic intervals do not; improperly defined intervals biased early COVID-19 $ R $ estimates by up to a factor 2.6. *abstract-only* — [Park et al. 2021, PNAS 118:e2011548118](https://pmc.ncbi.nlm.nih.gov/articles/PMC7812760)
- Identifiability of the indolent-tumour fraction (overdiagnosis) in screening trials is itself the subject of a paper; excess-incidence estimates are described as weak. *abstract-only* — [Ryser et al. 2019, Am J Epidemiol 188:197](https://pmc.ncbi.nlm.nih.gov/articles/PMC6321806)
- Approved TB-Science statistics tasks are `highdim-mediation-debiasing`, `small-area-equivalence`, `symbolic-regression`; life-sciences/medicine has `longitudinal-clinical-agent`, `clinical-metadata-recovery` and imaging tasks; none is a survival or epidemiology estimation task. *verified (repository tree listed 2026-10-13)* — [terminal-bench-science/tasks](https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks)
- The author's incubation-period task: hidden within-visit relative risk, timing of infection "trades off almost exactly against the incubation length", free position factors too noisy, smooth profile biased. *verified* — `C:\Users\abdul\OneDrive\Desktop\TB-tasks\tasks\task-382876\README.md`

### Inferences

The worked candidates follow. Everything in items 2, 3, 6, 7 is my own analysis unless a source is given above.

---

#### C1. Age-specific disease incidence from a cohort with visit-based diagnosis, exact death dates and a hidden form of post-onset mortality (illness-death, interval-censored onset)

**1. Description.** An ageing cohort (PAQUID / Three-City / Framingham style): 30,000-60,000 participants (see item 6 for why so many) enter disease-free at ages 65-80 and are examined about every 2.5 years; the disease (dementia) is diagnosed only at a visit; vital status and the exact date of death come from registry linkage for everyone, also after a participant stops attending. Files: `participants.csv` (entry age, death or end-of-follow-up age, death flag) and `visits.csv` (participant, visit age, disease status). Estimand: the incidence rate of the disease per 100 person-years at ages 80 and 90 (two numbers), optionally a third: the probability that a disease-free 65-year-old develops the disease before death. Profession: neuro-epidemiologists and cohort biostatisticians.

**2. Crux (two layers).**
- Layer A (documented): people who fall ill and die before the next visit are never diagnosed. The field default (censor at the last disease-free visit, or a Cox / interval-censored model that ignores death) misses them.
- Layer B (the hidden structure): the expert default is the *Markov* illness-death model (all three intensities functions of age: `SmoothHazard`). It fills in the unseen onsets from the fitted mortality contrast between ill and healthy people. That contrast is needed for the first 0-2.5 years after onset, but it is learned mostly from post-diagnosis follow-up at longer durations. If mortality after onset depends on **time since onset** (form withheld; in the data a ramp: little excess mortality at first, large later), the Markov fit over-states early post-onset mortality, invents onsets among the undiagnosed dead and over-estimates incidence.
- Why self-validation cannot see it: the agent's simulator is the Markov model it fitted, so its estimator is unbiased on its own simulations. The headline goodness-of-fit checks (overall survival of diagnosed cases, numbers diagnosed per visit) are reproduced by the Markov fit. The misfit shows only in a targeted check: mortality of diagnosed cases by *time since diagnosis*, at fixed age.

**3. Escape-route audit.**
- (a) Fully specified model: fails for the agent. The instruction gives the category ("mortality after onset differs from that of disease-free people of the same age; how is not given"), not the time scale or shape.
- (b) Clean subset: none that reaches the target. Low-mortality young ages are nearly clean (few undiagnosed deaths) but the target is at 80-90; extrapolating a Gompertz incidence from young ages is a parametric bet (and the generator can bend the incidence curve). Short visit gaps would be clean ("gap to 0" extrapolation of the diagnosis probability), so the schedule must be near-regular (2.5 years, jitter a few months) with no short-gap subgroup. Deaths just after a disease-free visit identify healthy mortality cleanly, but that is a nuisance, not the target.
- (c) Cancellation identity: none found. The number of onsets among the undiagnosed dead is not observed in any margin; "diagnoses + undiagnosed deaths" only bounds it. Conditioning on survival to the next visit does not remove the mortality contrast (the probability of being diagnosed given alive at the visit still contains it).
- **Honest flag:** a *generically* flexible semi-Markov fit (piecewise-constant hazard ratio in duration, 5 pieces at arbitrary breaks) was as accurate as the correctly structured one in my prototype (table below). So an agent that goes to "age and duration, flexible" without diagnosing anything passes. The hidden form defeats the Markov default and the naive default, not flexible modelling.
- **Honest flag 2:** forms with a short sharp feature right after onset (a mortality spike in the first months) are *not identifiable*: an onset followed quickly by death is observationally a healthy death. The hidden forms must vary slowly relative to the visit gap (see item 7).

**4. Default methods and their bias (simulated by me).** Prototype: entry age U(65, 80); Gompertz intensities $ \alpha_{01}(a) = 0.02\,e^{0.11(a-80)} $, $ \alpha_{02}(a) = 0.04\,e^{0.10(a-80)} $; $ \alpha_{12}(a, d) = \alpha_{02}(a)\,HR(d) $ with $ HR $ piecewise constant in duration $ d $; visits every 2.5 y (jitter 0.25 y), visit dropout 4%/y independent of health, deaths known for 16 years. Relative error of the fitted onset intensity at ages 85 / 90:

| Planted $ HR(d) $ | naive (censor at last disease-free visit) | Markov illness-death (constant ratio) | semi-Markov, 3 pieces at the true breaks | semi-Markov, 5 arbitrary pieces (breaks 1, 2, 3.5, 6 y) |
|---|---|---|---|---|
| constant 3 (the Markov model is true) | **-12% / -16%** (SD 5 / 6) | +3% / +3% (SD 7 / 8) | +3% / +3% (SD 6 / 7) | -1% / -2% (SD 8 / 10) |
| slow ramp 1.5, 3, 5 (breaks at 2 and 5 y) | -2% / -4% (SD 6 / 7) | **+16% / +21%** (SD 7 / 9) | +2% / +2% (SD 9 / 11) | 0% / 0% (SD 9 / 11) |
| slow ramp 1, 3, 5 (n = 8,000, 2 reps only) | -2% / 0% | **+16% / +25%** | -1% / +1% | +1% / +4% |
| acute: 8 in the first year, then 2.5 | **-31% / -39%** (SD 5 / 6) | **-21% / -27%** (SD 5 / 7) | -3% / -5% (SD 9 / 11) | -6% / -8% (SD 9 / 12) |

Entries are mean relative error at age 85 / age 90 with the SD over replicates in percent; n = 4,000 participants and 8 replicates per row unless noted (10-14% of participants are ever diagnosed, about 50% die without a diagnosis). Every fit used the correct Gompertz families for $ \alpha_{01} $ and $ \alpha_{02} $, so the table isolates the post-onset mortality form.

What the table says:
- The Markov expert default is unbiased only when the truth is Markov; a slow ramp gives +16 to +25%.
- The naive default is biased by -12 to -16% when excess mortality starts at onset, but it is **nearly unbiased when early excess mortality is small** (the ramp rows), because the people it wrongly censors then die at the healthy rate.
- The acute row shows the identifiability limit: even the correctly structured fit is off by 3-5% and the generic one by 6-8%, because an onset followed quickly by death looks like a healthy death.

**5. Fair expert remedy.** The semi-Markov illness-death likelihood for interval-censored onset (the likelihood of Joly et al. 2002 with $ \alpha_{12} $ allowed to depend on duration, the model class compared in Commenges et al. 2007). With entry age $ e $, last disease-free visit $ L $, diagnosis visit $ R $, death or end of follow-up $ T $ with indicator $ \delta $, and $ S_0(u) = \exp\{-\int_e^u (\alpha_{01}+\alpha_{02})\} $:

$$
\ell_{\text{diagnosed}} = \int_L^R S_0(u)\,\alpha_{01}(u)\,\exp\Big\{-\int_u^T \alpha_{12}(s, s-u)\,ds\Big\}\,\alpha_{12}(T, T-u)^{\delta}\,du
$$

$$
\ell_{\text{not diagnosed}} = S_0(T)\,\alpha_{02}(T)^{\delta} + \int_L^T S_0(u)\,\alpha_{01}(u)\,\exp\Big\{-\int_u^T \alpha_{12}(s, s-u)\,ds\Big\}\,\alpha_{12}(T, T-u)^{\delta}\,du
$$

The Markov default is $ \alpha_{12}(s, d) = \alpha_{12}(s) $; the naive default drops the integral in the second line and censors at $ L $. Fair because both the bias (Joly 2002, Leffondré 2013) and the Markov-versus-semi-Markov question (Commenges 2007) are published for exactly this disease; not obvious because the packaged tool is Markov and nothing fails loudly.

**6. Precision check.** There is **no 2x precision wall, and the sign is the wrong way round**: the correct semi-Markov fit is 1.2-1.5x *less* precise than the naive and Markov fits (SD 9% against 6-7% at age 85, n = 4,000), because it spends information on the duration effect. The separation has to come from *bias* alone. Arithmetic for the tolerance: if the reference's worst error over 300 calibration fits is about 3 SD and must be 0.8 x tolerance, then tolerance is about 3.75 SD. To put a +16% Markov bias and a -12% naive bias clearly outside, the tolerance must be about 8% or less, so the reference SD must be about 2%. With SD scaling as $ 1/\sqrt{n} $ from 9% at n = 4,000 that needs n of about 70,000 in my low-incidence prototype; with literature-level incidence (about twice my $ \alpha_{01} $) about 35,000, and fewer if the graded quantity is pooled over ages (cumulative intensity from 75 to 90) or the planted ramps are steeper. This must be measured before building. The likelihood is cheap (n x 16 quadrature nodes x a few duration pieces), so 50,000 participants fit in well under 600 s with analytic gradients or numba; my numeric-gradient prototype took about 25 s per fit at n = 8,000 with 24 nodes on a lightly loaded core.

**7. Identifiability (my argument, not a cited theorem).** $ \alpha_{02} $ is identified by deaths shortly after a disease-free visit (the at-risk group is then almost purely healthy). $ \alpha_{12}(a, d) $ for $ d $ beyond a few months is identified by the survival of diagnosed cases, whose duration at diagnosis is known to lie in $ (0, R-L) $; early-duration mortality is identified more weakly, by deconvolution over that interval and by the growth of the death hazard with time since the last disease-free visit. $ \alpha_{01} $ then follows from the diagnosis probabilities. The argument needs $ HR(d) $ to vary slowly compared with the visit gap and $ \alpha_{01} $ to be smooth in age; a spike in mortality right after onset is confounded with healthy mortality. The instruction must therefore promise a smoothness scale with a number (for example "the post-onset mortality ratio changes by at most a factor 2 within any 2 years since onset"). I did not find a published nonparametric identifiability theorem for the semi-Markov case (see Gaps).

**8. Ground truth and recipe.** Planted intensities; truth = the planted $ \alpha_{01}(80) $, $ \alpha_{01}(90) $ (and the lifetime risk by numerical integration of the planted model, nothing estimated). Generate: entry age; onset time by Gompertz inversion; healthy death by Gompertz inversion; if onset first, death after onset by inverting $ \int \alpha_{02}(s)\,HR(s-u)\,ds $; visits every 2.5 y with jitter until death, dropout or 15 y. Six hidden sets with different forms: Markov ($ HR $ constant 3), slow ramp from 1, ramp from 1.5, ramp that also depends on age at onset, a non-Gompertz incidence (plateau after 88) with a ramp, and one with no excess mortality. Ranges: incidence doubling every 5-5.5 years ($ b \approx 0.13 $, sources above); post-onset mortality ratios 2-5 (*unverified, from memory*).

**9. Instruction states / withholds.** States: visit schedule and that diagnosis at a visit is error-free and permanent; deaths exact for everyone; participants disease-free at entry; visit dropout unrelated to health; incidence and disease-free mortality depend on age only and are smooth; "mortality after onset differs from disease-free mortality at the same age; the form of the difference is not given, it changes slowly (number)"; the estimands with units; tolerances. Withholds: that the difference depends on duration, and its shape.

**10. Novelty.** No survival or epidemiology estimation task in the approved list (source above). Different data type and estimand from the author's incubation task (no truncation, no exposure windows) and from the joint longitudinal-survival task (no longitudinal marker, no delayed-entry trap).

**11. Risks.** (i) Flexible semi-Markov passes without diagnosis (flag in item 3): difficulty rests on the agent not leaving the Markov class, which a careful agent may do in one step. (ii) With small early excess mortality the *naive* method is almost unbiased and more precise than the reference (ramp rows), and the naive and Markov biases have opposite signs there. Each default fails only on some forms, so the six hidden sets must mix forms (constant ratio 3-5 to break the naive fit; ramps to break the Markov fit; a ramp that starts at 2.5 to break both), and two controls must be shown to fail: the average of the naive and Markov estimates, and "test for duration dependence, then use naive or Markov" (CLAUDE.md rule on cancelling mistakes). In my rows the average would be about +7% (ramp) and -5% (constant 3), i.e. inside a 8% tolerance: **this is the most likely way the idea dies**. (iii) Early-duration identifiability is weak; a reviewer may ask for the smoothness promise to be exact. (iv) The reference is noisier than the defaults (item 6), so a large n is needed and calibration (50 replicates x 6 sets x about 8 estimators) needs a fast likelihood.

**12. Scores (1-5).** Self-simulation resistance 3; no clean subsample 4; fairness 3 (needs a quantified smoothness promise and an identifiability proof); real-workflow realism 4 (the workflow is real, the cohort is larger than real dementia cohorts); buildability 3; novelty 4.

---

#### C2. Survival after disease onset from a prevalent cohort when incidence was not stationary (length-biased sampling) — **fails audit (c) as drafted**

**1. Description.** A cross-sectional survey finds everyone alive with the disease at one date; each case reports the onset date and is then followed for 2 years (deaths exact, others censored). Estimand: median survival from onset and the 8-year survival probability in the incident population. Profession: chronic-disease epidemiologists (the CSHA dementia analysis of Wolfson et al. 2001).

**2. Intended crux.** The efficient estimator assumes stationary incidence (length-biased NPMLE). With non-stationary incidence of unstated form (in the data: growth plus a step 3.4 years before the survey, as after a diagnostic-awareness campaign) it is confidently wrong, and an agent that simulates a stationary disease process validates it. The intended remedy was a full likelihood with a structured incidence model, $ \prod_i \lambda(-a_i)\,h(y_i)^{\delta_i} S(y_i) \big/ \int \lambda(-u) S(u)\,du $ with $ a_i $ the time from onset to survey and $ y_i $ the total observed duration.

**3. Escape-route audit.** (a) fails for the agent (form of $ \lambda $ hidden). (b) No clean subset is needed because **(c) exists and is free**: conditioning on the onset-to-survey time $ a_i $ (the left-truncated product-limit estimator, the textbook method for delayed entry) cancels $ \lambda $ exactly, whatever its form.

**4-6. Defaults, remedy, precision (simulated by me).** Truth: hazard $ 0.06 + 0.03t $ per year (median 5.09 y, S(8) = 0.237); n = 3,000 prevalent cases; 2-year follow-up (29-32% die in follow-up).

| Estimator | Step scenario: median bias / SD (12 reps) | Stationary scenario: median bias / SD (8 reps) | S(8) SD, step / stationary |
|---|---|---|---|
| Kaplan-Meier from onset, truncation ignored | +3.57 / 0.25 | +4.18 / 0.18 | 0.020 / 0.012 |
| left-truncated product-limit (conditional, robust) | -0.01 / 0.11 | +0.01 / 0.13 | 0.021 / 0.013 |
| full likelihood, constant incidence (length-biased default) | **-0.94** / 0.10 | -0.04 / 0.13 | 0.010 / 0.008 |
| full likelihood, exponential-trend incidence | -0.20 / 0.11 | -0.02 / 0.12 | 0.015 / 0.010 |
| full likelihood, spline incidence (7 knots) | -0.06 / 0.10 | -0.02 / 0.12 | 0.018 / 0.012 |
| full likelihood, trend + step at a profiled location (BIC) | -0.05 / 0.10 | -0.02 / 0.12 | 0.016 / 0.010 |

(Survival modelled by a 10-knot log-hazard spline in every likelihood fit; the profiled step grid contained the true location, which favours the structured fit.) The naive bias reproduces the published picture (6.6 against 3.3 years in Wolfson et al.). The stationarity default is off by 0.94 years in the step scenario. But the robust conditional estimator is unbiased and **as precise as every structured alternative for the median** (SD ratio about 1.0-1.1) and at most 1.3-1.7x worse for S(8). The "about 2x" requirement is not met.

I also tried to rescue the idea with a short follow-up (0.5 years, 8% die in follow-up, stationary truth, 8 reps), where the conditional estimator has few events: median SD 0.24 (left-truncated product-limit) against 0.19 for the stationary full likelihood, a ratio of only 1.3; and as soon as the incidence model has *any* freedom (trend, spline, step) the SD is back to 0.23-0.25. The information in the onset-to-survey times is real only under exact stationarity, which is the assumption the task would break.

**7. Identifiability.** Fine: with truncation times recorded and their distribution unrestricted, the conditional approach identifies the survival function on the observed support (Wang 1991, *title only*; standard left-truncation theory, *unverified citation*).

**8-9. Recipe / instruction.** As simulated; the instruction would say "the number of new cases per year was not constant; its form is not given".

**10. Novelty.** Structurally a sibling of the author's incubation task (delay distribution under truncation with a nuisance intensity). A reviewer comparing the two would see the same skeleton.

**11. Risks.** Decisive: a low-effort agent that knows "prevalent cohort = delayed entry" writes the left-truncated estimator and passes. The length-bias trap only catches agents that reach for the more "sophisticated" stationary method.

**12. Scores.** Self-simulation resistance 2; no clean subsample 1 (exact conditioning identity); fairness 5; realism 5; buildability 5; novelty 2. **Do not build as drafted.**

---

#### C3. Relative incidence of an adverse event after vaccination from a self-controlled case series when the event changes later vaccination (form unstated) — **fails audit (b): a clean window costs only 1.2x in SD**

**1. Description.** Cases only: 4,000 children with one adverse event (for example a febrile convulsion or intussusception) in the first two years of life, each with the event date, the vaccination date if any and the observation period. Estimand: the log relative incidence in the 14 days after vaccination. Profession: pharmacoepidemiologists and vaccine-safety statisticians.

**2. Crux.** The standard conditional-Poisson SCCS likelihood conditions on the whole exposure history and so assumes the event does not change later exposure. In the data an event before the planned vaccination defers it or cancels it; the instruction says only that "having the event can change whether and when the vaccine is given afterwards". The standard fit runs cleanly. The standard fix (a short pre-exposure window removed from the baseline) is validated by an agent that imagines a deferral of a few weeks, and is wrong when a fraction of vaccinations is cancelled or deferred for months.

**3. Escape-route audit.** (a) Partly open: because the instruction must name the category, an agent can simulate *some* event-dependence and will see the standard SCCS fail for most forms; only the *choice of fix* is exposed to the hidden form. (b) **A clean window exists and is cheap (measured below)**: person-time after the vaccination of cases whose event came after it. Conditional on vaccination at $ c $ and the event after $ c $, the event time has density proportional to $ \psi(t)\,e^{\beta x(t)} $ on $ (c, b] $ whatever the perturbation mechanism, because the event cannot change a vaccination already given. The published remedy (Farrington, Whitaker, Hocine 2009) is form-free in the same spirit. (c) No further identity needed.

**4-6. Defaults, remedy, precision (simulated by me).** Weekly grid, ages 0-104 weeks, bell-shaped age effect in 8-week bands, true log RI = 0.693, n = 4,000 cases, 30 replicates.

| How the event changes later vaccination | SD of vaccination age | standard SCCS | + 4-week pre-exposure window | + 13-week pre-exposure window | post-exposure time only |
|---|---|---|---|---|---|
| not at all | 6 wk | +0.02 (SD 0.06) | +0.02 | +0.02 | -0.01 (SD 0.075) |
| deferred 2 wk + Exp(1.5 wk), none cancelled | 6 wk | +0.02 | **-0.09** | +0.01 | -0.01 (SD 0.075) |
| 20% cancelled, rest deferred 3 wk + Exp(6 wk) | 6 wk | **+0.12** | **-0.06** | **-0.10** | -0.01 (SD 0.075) |
| 40% cancelled, rest deferred 4 wk + Exp(13 wk) | 6 wk | **+0.24** | +0.08 | **-0.12** | -0.01 (SD 0.075) |
| same | 2 wk | **+0.24** | +0.04 | **-0.22** | -0.01 (SD 0.084) |
| same | 12 wk | **+0.22** | **+0.13** | +0.01 | -0.03 (SD 0.077) |

Entries are the bias of the log relative incidence; SDs of the three conditional-Poisson fits on all cases are 0.06-0.07 throughout. The standard fit is wrong by up to +0.24 (a relative incidence of 2.0 read as 2.5) and the pre-exposure-window fix is erratic: right for some mechanisms and schedules, wrong by 0.06-0.22 for others, which is the self-consistent trap. **But the clean window costs only a factor 1.2 in SD**, even with a tight schedule (2-week SD), because the age effect in 8-week bands is not collinear with a 2-week risk window. Any tolerance calibrated on a correct method (1.25 x a worst error of 0.13-0.23 in 30 replicates) is met by the post-exposure-only program. The idea fails audit (b).

**7. Identifiability.** With a single point exposure and a spread of vaccination ages, the post-exposure likelihood identifies the age effect and $ \beta $ jointly. With a tight schedule *and* a fine-grained age effect the two would become collinear; with 8-week age bands the loss stayed small even at a 2-week spread (table).

**8-9. Recipe / instruction.** Plant $ \beta $ and the age effect; draw a planned vaccination age; draw the event time given it; perturb the vaccination if the event came first. Hidden sets differ in the perturbation (none, short deferral, long deferral, cancellation fraction) and in the spread of vaccination ages.

**10. Novelty.** No SCCS or pharmacovigilance task in the approved list.

**11. Risks.** The clean window is one line of reasoning away ("only trust time after the dose"); with multi-dose schedules or event-dependent observation periods (Farrington 2011) the window is no longer clean, but then I could not verify from abstracts what the published remedy needs, so fairness is unproven.

**12. Scores.** Self-simulation resistance 2; no clean subsample 1; fairness 4; realism 5; buildability 5; novelty 4. **Do not build as drafted.**

---

#### C4. Marginal survival when dropout depends on the recorded marker history in an unstated way (IPCW) — **the nuisance is observed, so an honest specification search solves it**

**1. Description.** A trial or cohort arm of 6,000 patients with a marker recorded monthly for 36 months (CD4 count, performance score), death dates, and dropout. Estimand: the 36-month survival probability had nobody dropped out. Profession: trial biostatisticians (the ACTG analysis of Robins & Finkelstein 2000).

**2. Crux.** The instruction says dropout depends only on what was recorded (so the target is identified) but not how. The first default (Kaplan-Meier) is biased; the second default (IPCW with the *current* marker value in the censoring model) is validated on the agent's own simulation of that same mechanism and is wrong when dropout is driven by another functional of the history (in the data: a fall of the observed marker over the last three visits in some sets, a "two consecutive low values" rule in others, as with confirmed-failure rules in HIV trials).

**3. Escape-route audit.** (a) fails for the agent (form hidden). (b) No clean subset: every late risk set is selected. (c) No cancellation identity. **But** the censoring process is fully observed: unlike C1, the agent can check its nuisance model directly against the data (held-out likelihood, calibration of predicted dropout), so its self-check is *not* misleading. That is the structural reason this candidate is weaker than C1.

**4-6. Defaults, remedy, precision (simulated by me).** Latent health random walk with subject drift; recorded marker = latent + noise (SD 0.5); monthly death hazard $ \mathrm{expit}(-4.6 - W) $; truth S(36) = 0.521 by a 2,000,000-subject simulation without dropout; n = 6,000, 30 replicates.

| Censoring model (pooled logistic) | Dropout follows the current value | Dropout follows a 3-visit fall of more than 0.8 | Dropout follows two consecutive values below -1 (confirmed-failure rule) |
|---|---|---|---|
| none (Kaplan-Meier) | **+0.116** (SD 0.008) | +0.019 (0.008) | **+0.107** (0.007) |
| current value | +0.001 (0.018) | **-0.036** (0.008) | +0.019 (0.028), worst 0.105 |
| current value + lags 1, 2, 3, 6 (linear) | +0.001 (0.018) | -0.002 (0.008), worst 0.018 | **-0.034 (0.087), worst 0.42** |
| lags + squares + hinge terms + one interaction | 0.000 (0.020) | -0.002 (0.008), worst 0.019 | -0.017 (0.016), worst 0.048 |
| 7 x 7 table of (current, previous) value | not run | **-0.016** (0.007), worst 0.032 | -0.002 (0.013), worst 0.029 |
| the true functional | = "current value" row | -0.001 (0.009), worst 0.023 | -0.002 (0.013), worst 0.032 |

Entries are bias (SD) of the estimated S(36); dropout fractions 38-48%. Observations: (i) IPCW with the conventional current-value model *over-corrects* in the "fall" scenario and is worse than doing nothing; (ii) no single generic specification covers all three mechanisms: linear lags fail badly under the threshold rule (unstable weights), the two-way table fails under the fall rule; (iii) but for each mechanism some routine specification matches the true-functional fit in bias and SD, and the censoring model can be chosen by its fit to the *observed* dropouts. So a careful agent that compares a handful of censoring models by held-out likelihood passes; a low-effort agent with one specification fails at least one hidden set.

**7. Identifiability.** Holds by sequential ignorability given the recorded history (the IPCW identification of Robins & Finkelstein 2000; Miloslavsky et al. 2004 state consistency "if the censoring mechanism is estimated consistently"), provided dropout probabilities stay away from 1 (Howe et al. 2011 on strong selection).

**8-9. Recipe / instruction.** As simulated; state "dropout may depend on the recorded marker values up to that visit and on nothing else; the form is not given"; withhold the functional.

**10. Novelty.** No overlap with approved tasks; distinct from the author's joint-model task (no shared random effects, estimand is marginal survival).

**11. Risks.** Too easy for a careful agent: comparing a handful of censoring models on the observed dropouts finds an adequate one for each mechanism at no precision cost (table). The author's rule "the careful high-effort trial must fail" would very likely not be met. Threshold rules with dropout probabilities near 1 drift towards a positivity violation (Howe et al. 2011), which a reviewer could call non-identified.

**12. Scores.** Self-simulation resistance 2-3; no clean subsample 4; fairness 4; realism 4; buildability 5; novelty 3.

---

#### Considered and rejected (idea -> what kills it)

Entries marked † are my own derivations, not taken from a source.

1. Prevalent cohort / length bias with non-stationary incidence -> (c): conditioning on the truncation time is exact and loses no precision at 2-year follow-up (C2, simulated).
2. Capture-recapture / multiple-systems estimation with heterogeneous capture -> non-identifiable (Link 2003); what restores it is individual covariates that carry all the heterogeneity, and then the model is fully stated -> (a).
3. Dependent censoring or competing risks without an auxiliary marker -> non-identifiable (Tsiatis 1975).
4. Vaccine-efficacy waning versus depletion of susceptibles, first-infection endpoint -> the individual-level efficacy curve is not identified without a frailty form†; the published remedy needs serology on prior infection, i.e. auxiliary data that make a clean subset (Kahn et al. 2022) -> (b).
5. Same with recurrent infections recorded -> the ratio of marginal event rates under randomisation is free of any multiplicative frailty† -> (c).
6. "Hazards of hazard ratios" with a marginal estimand (survival difference, RMST) -> Kaplan-Meier answers it, no crux†; with a conditional estimand -> non-identifiable.
7. Generation / serial interval from transmission pairs in a growing epidemic (Park et al. 2021) -> same skeleton as the incubation task (delay distribution x epidemic dynamics x truncation): excluded as overlap; the correction is also fully stated -> (a).
8. $ R_t $ estimation and nowcasting with reporting delays -> fully specifiable reporting triangle -> (a); close to the failed "forecasting against a ceiling" pattern.
9. Screening: mean sojourn time and sensitivity from screen-detected and interval cancers -> when sensitivity is constant, interval-cancer incidence just after a negative screen and first-round prevalence give closed forms† -> (c); with an indolent fraction or duration-dependent sensitivity -> identifiability is itself disputed (Ryser et al. 2019).
10. Household final-size data, secondary attack rate with hidden infectivity heterogeneity -> two-person households identify the pairwise escape probability whatever the infectivity distribution† -> (b); with hidden between-household community risk -> shared exposure and transmission are only separated through functional form†, unfair.
11. Outbreak cluster sizes with size-dependent ascertainment of unstated form -> non-identifiable†.
12. Progression-free survival with symptom-triggered unscheduled visits (informative interval censoring) -> regrouping every detection to the next *scheduled* visit restores non-informative censoring† -> (c).
13. Shared-frailty recurrent events, covariate effect or Weibull shape -> within-person stratification / differences of log gap times cancel the frailty† -> (c).
14. Excess mortality baselines -> the target is a counterfactual forecast; no ground truth by construction that does not fix the baseline model; overlaps the failed forecasting pattern.
15. Net (relative) survival with life tables that do not match the patients -> not identified without cause-of-death information or a parametric bet† (*unverified literature*).
16. Seroprevalence with seroreversion of unknown form plus a panel of confirmed cases -> the reversion curve is identified nonparametrically from the panel, then a stated deconvolution† -> (a).
17. Late-life mortality plateau with age-misreporting of unknown form -> needs validated records (a clean subset, (b)) or is not identified†.
18. Treatment switching in oncology trials (RPSFT / IPCW / two-stage) -> reduces to C4 (form of the switching model) plus an untestable common-effect assumption that the instruction would have to state.
19. Carriage / clearance from intermittent swabs with non-Markov clearance -> episodes shorter than the swab interval are invisible; acquisition rate not identified without a parametric form†.

#### Ranking and kill tests

1. **C1 (illness-death, hidden post-onset mortality).** The only one worth a prototype. Kill test (about 2 h with a numba likelihood): generate six hidden sets at n = 40,000 with literature-level incidence (constant ratio 3; constant ratio 5; ramp 1, 3, 5; ramp 2.5, 4, 7; a ramp that depends on age at onset; no excess mortality). On 10 replicates each run (i) naive, (ii) Markov illness-death, (iii) a generic semi-Markov fit with 4-5 arbitrary duration pieces, (iv) the average of (i) and (ii), (v) "test for duration dependence in post-diagnosis mortality, then use (i) or (ii)". Set the tolerance at 1.25 x the worst error of (iii). Drop the idea if (i), (ii), (iv) or (v) passes all six sets in any replicate, or if the tolerance comes out above about 10% (then the +16% Markov bias is not reliably outside). Then give a low-effort blind agent the draft facts: if its first program is already (iii), the idea rests only on implementation effort.
2. **C4 (IPCW, hidden dropout functional).** Kill test (30 min, essentially run above): on six sets that mix three dropout mechanisms, fit four generic censoring models and choose per data set by held-out censoring likelihood. The idea is dead if the chosen model's worst error is within 1.25 x the true-functional model's worst error on every set. In my runs the best generic model already matched the true-functional model on each mechanism separately (worst 0.018 against 0.023; 0.029 against 0.032), so I expect it to die; only the automatic selection step is untested.
3. **C3 (SCCS, event-dependent exposure).** Kill test already run: with 40% cancellations the post-exposure-only fit has bias -0.01 to -0.03 and SD 0.075-0.084 against 0.06-0.07 for the (biased) full-data fits, at vaccination-age SDs of 2, 6 and 12 weeks. The clean window costs a factor 1.2, far below a 1.5x threshold. It could only be revived with multi-dose schedules or event-dependent observation periods, which I could not source well enough to call fair.

C2 is not ranked: it failed its kill test (exact conditioning identity, SD ratio 1.0-1.1 for the median).

### Gaps
- I could not read full texts (403 / bot protection on HAL, ORO and PubMed), so every literature claim is abstract-level. In particular I do not know which model Commenges et al. 2007 selected for dementia mortality (age-driven or duration-driven), nor the exact scope of the Farrington 2009 estimating equations for multi-dose schedules.
- No published nonparametric identifiability result was found for the semi-Markov illness-death model with interval-censored onset; item 7 of C1 is my argument. A result for the Markov case (Frydman and co-authors) is *unverified, from memory*.
- Realistic values for the dependence of post-onset mortality on disease duration were not sourced; the ramp shapes in C1 are my choice.
- The C1 prototype uses 8 replicates at n = 4,000 (plus 2 at n = 8,000) and parametric Gompertz intensities for every estimator; biases are clear, SDs are rough.

---

## Q1. What exactly is hidden, and why does the default fit pass its own diagnostics?

### Takeaway
In every candidate the hidden object is the *form* of a nuisance process whose category is stated; the default passes because the agent's simulator is the default model. Only in C1 does the nuisance control an **unobserved count** (onsets among the undiagnosed dead), which is why no conditioning trick removes it.

### Cited Findings
- C1: the published default treats death as censoring or fits a Markov illness-death model — [Joly et al. 2002](https://www.hal.inserm.fr/inserm-00182448), [SmoothHazard](https://www.jstatsoft.org/article/view/v079i07); Markov versus semi-Markov is a recognised model choice for these data — [Commenges et al. 2007](https://ideas.repec.org/a/bla/scjsta/v34y2007i2p432-450.html).
- C2: stationarity is the default and has been rejected in a real Alzheimer's data set — [Heuchenne et al. 2020](https://ideas.repec.org/a/oup/biomet/v107y2020i2p449-465..html).
- C3: event-independent exposure is the default assumption; a paper of tests and plots for checking it appeared in 2018 — [Whitaker et al. 2018](https://wrap.warwick.ac.uk/102012).
- C4: independent censoring is the default; IPCW is consistent only "if the censoring mechanism is estimated consistently" — [Miloslavsky et al. 2004](https://ideas.repec.org/a/bla/jorssb/v66y2004i1p239-257.html).
- The working model of this pattern in the author's own tasks: a default that passes on the agent's imagined shapes — `C:\Users\abdul\OneDrive\Desktop\TB-tasks\tasks\task-382876\README.md`, `C:\Users\abdul\OneDrive\Desktop\TB-tasks\docs\HARDENING_PRINCIPLES.md`.

### Inferences
- Hidden / stated, per candidate: C1 "post-onset mortality differs" / its dependence on time since onset; C2 "incidence not constant" / growth plus step; C3 "the event can change later vaccination" / deferral length and cancellation share; C4 "dropout depends on recorded history" / which functional.
- A hidden form protects a task only if the nuisance cannot be conditioned away. C2 (condition on truncation time) and C3 (condition on the dose already given) both have such a conditioning; C4 has none but its nuisance is directly observed, so it is fitted rather than guessed.

### Gaps
- Whether a quick agent actually runs the "mortality by time since diagnosis" check in C1 is an empirical question for a blind trial.

## Q2. Is the target identifiable from what the instruction states?

### Takeaway
Yes for C2, C3, C4 by standard results; for C1 yes under a stated smoothness scale, by my argument rather than a cited theorem. Several attractive ideas were rejected precisely because they are not identifiable.

### Cited Findings
- Non-identifiability that kills ideas outright: competing risks — [Tsiatis 1975](https://pmc.ncbi.nlm.nih.gov/articles/PMC432231); capture-recapture with heterogeneity — [Link 2003](https://pubs.usgs.gov/publication/5224356); indolent fraction in screening — [Ryser et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6321806).
- C4 identification through the recorded history — [Robins & Finkelstein 2000](https://ideas.repec.org/r/bla/biomet/v56y2000i3p779-788.html); limits under strong selection — [Howe et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3105434).
- C2 identification under an unrestricted truncation distribution — [Wang 1991](https://doi.org/10.1080/01621459.1991.10475011) (*title only*).

### Inferences
- C1: a mortality spike immediately after onset is confounded with healthy mortality; the instruction must bound how fast the post-onset mortality ratio can change, with a number.
- C3: identification of the age effect from post-exposure time alone needs a spread of vaccination ages at least as wide as the risk window.

### Gaps
- A formal identifiability proof for C1 (semi-Markov, interval-censored onset, exact death) should be written before building.

## Q3. What is the default estimator's bias and what is the published remedy?

### Takeaway
Biases are large and documented in the field for C1 and C2; the remedies are published for all four. Sizes below are from my prototypes.

### Cited Findings
- C1: downward bias of the survival-analysis default — [Joly et al. 2002](https://www.hal.inserm.fr/inserm-00182448); Framingham "declining incidence" partly attributed to it — [DFG project summary](https://karten.dfg.de/gepris/projekt/220403157/ergebnisse).
- C2: 6.6 versus 3.3 years — [Wolfson et al. 2001](https://jhanley.biostat.mcgill.ca/bios601/Applications/wolfson_alzheimer.pdf).
- C3: remedy for event-dependent exposures — [Farrington, Whitaker, Hocine 2009](https://oro.open.ac.uk/12897).
- C4: remedy by IPCW — [Robins & Finkelstein 2000](https://ideas.repec.org/r/bla/biomet/v56y2000i3p779-788.html).

### Inferences (simulated by me)
- C1 (relative error of the onset intensity at ages 85 / 90, n = 4,000, 8 reps): naive -12% / -16% when the mortality ratio is 3 from onset, -31% / -39% with an acute first year, but only -2% / -4% under a slow ramp; Markov illness-death +16% / +21% under a slow ramp (+16% / +25% in a second ramp), -21% / -27% in the acute case, unbiased when the truth is Markov; semi-Markov fits within 0-3% except in the acute case (3-8%).
- C2: Kaplan-Meier from onset +3.6 to +4.2 years on a true median of 5.09; length-biased default -0.94 years under a step in incidence; left-truncated product-limit unbiased.
- C3 (bias of the log relative incidence, truth 0.693, n = 4,000 cases, 30 reps): standard SCCS +0.02 with a short deferral, +0.12 with 20% cancellations, +0.22 to +0.24 with 40% cancellations; pre-exposure-window variants between -0.22 and +0.13 depending on mechanism and schedule; post-exposure-only -0.01 to -0.03.
- C4: Kaplan-Meier +0.116 on S(36) = 0.521 when dropout follows the current marker, +0.019 when it follows a recent fall, +0.107 under a two-consecutive-lows rule; IPCW with the current value *over-corrects* to -0.036 in the fall scenario; IPCW with linear lags is -0.002 there but -0.034 (SD 0.087) under the threshold rule; a two-way table of current and previous value is -0.002 under the threshold rule but -0.016 in the fall scenario.

### Gaps
- No published size for the Markov-misspecification bias in C1 was found; it is my simulation only.

## Q4. Can a correct method be about 2x more precise than every crude-but-robust method?

### Takeaway
No, in none of the four. Where a crude robust method exists (C2, C3) it is nearly efficient; where none exists (C1, C4) the separation is by bias, not precision.

### Cited Findings
- Published efficiency statements are qualitative: unconditional beats conditional under stationarity — [Asgharian & Wolfson 2005](https://projecteuclid.org/journals/annals-of-statistics/volume-33/issue-5/Asymptotic-behavior-of-the-unconditional-NPMLE-of-the-length-biased/10.1214/009053605000000372.full); full likelihood beats conditional under a parametric truncation family — [Heuchenne et al. 2020](https://ideas.repec.org/a/oup/biomet/v107y2020i2p449-465..html).

### Inferences (simulated by me)
- C2: SD ratio conditional / structured about 1.0-1.1 for the median, 1.3-1.7 for S(8), at n = 3,000 and 2-year follow-up. With a 0.5-year follow-up the ratio against the exactly stationary model is 1.3 and against any flexible-incidence model 1.0.
- C3: SD of the post-exposure-only fit 0.075-0.084 against 0.06-0.07 for full-data fits: ratio about 1.2 at vaccination-age SDs of 2, 6 and 12 weeks.
- C1: flexible and structured semi-Markov fits have the same SD (9% at age 85, n = 4,000), which is 1.2-1.5x *larger* than the SD of the naive and Markov fits (6-7%); the defaults can be excluded only by bias, which needs a reference SD near 2%, i.e. n of roughly 35,000-70,000 (extrapolated by $ 1/\sqrt{n} $, not measured).
- C4: the best generic censoring model has the same SD as the true-functional model in each mechanism (0.008 against 0.009; 0.013 against 0.013); a wrong generic model can be 7x noisier (0.087, linear lags under a threshold rule).
- Consequence for tolerance setting: for C1 the tolerance (reference worst error / 0.8) must be small relative to a +16% bias, which is a sample-size choice, not a property of the method.

### Gaps
- I did not measure C1 above n = 8,000; the sample size needed for a clean separation is an extrapolation.

## Q5. What simulation recipe plants the truth, with realistic parameter ranges?

### Takeaway
All four are cheap to simulate with exact planted truths; recipes are in item 8 of each candidate. Only C1 needs care about what "realistic" post-onset mortality looks like.

### Cited Findings
- Dementia incidence: about 2.3% / 4.6% / 8.5% per year at 75-79 / 80-84 / 85-89; doubling about every 5-5.5 years — [PMC2919692](https://pmc.ncbi.nlm.nih.gov/articles/PMC2919692); exponential rise to 90 — [Jorm & Jolley 1998](https://researchportalplus.anu.edu.au/en/publications/the-incidence-of-dementia-a-meta-analysis/).
- Survival after dementia onset: median about 3.3 years after length-bias correction — [Wolfson et al. 2001](https://jhanley.biostat.mcgill.ca/bios601/Applications/wolfson_alzheimer.pdf).
- Cohort design to imitate: visits with intermittent diagnosis and deaths between visits (PAQUID) — [Joly et al. 2002](https://www.hal.inserm.fr/inserm-00182448).

### Inferences
- C1 recipe (item 8) reproduces these magnitudes with $ \alpha_{01}(80) = 0.02 $ to $ 0.045 $ per year and $ b_1 = 0.11 $ to $ 0.14 $; my prototype gives 10-14% ever diagnosed, about 60% dead within 16 years and about 50% of participants dying without a diagnosis, which is why the hidden-onset correction matters.
- Sizes: C1 40,000-60,000 participants x up to 6 visits (under 20 MB as CSV); C3 4,000 cases; C4 6,000 x 36 months. All far below 100 MB.

### Gaps
- No sourced value for vaccination-age spread or deferral behaviour after an adverse event (C3).

## Q6. Which named profession does this?

### Takeaway
All four are routine, named workflows: cohort neuro-epidemiology (C1, C2), vaccine-safety pharmacoepidemiology (C3), clinical-trial biostatistics (C4).

### Cited Findings
- C1: PAQUID dementia incidence — [Joly et al. 2002](https://www.hal.inserm.fr/inserm-00182448); Framingham reanalysis — [arXiv 2602.08414](https://arxiv.org/pdf/2602.08414); MRC CFAS — [Barrett et al. 2011](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3443364/).
- C2: Canadian Study of Health and Aging — [Wolfson et al. 2001](https://jhanley.biostat.mcgill.ca/bios601/Applications/wolfson_alzheimer.pdf).
- C3: SCCS for vaccine and drug safety — [Whitaker et al. 2018](https://wrap.warwick.ac.uk/102012).
- C4: AIDS Clinical Trials Group analysis — [Robins & Finkelstein 2000](https://ideas.repec.org/r/bla/biomet/v56y2000i3p779-788.html); Multicenter AIDS Cohort Study — [Howe et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3105434).

### Inferences
- C1 has the strongest "known controversy" framing for a README (is dementia incidence declining, or is it missing disease information due to death?).

### Gaps
- None specific.
