# Applied stochastic processes (statistical neuroscience, ion channels, population/statistical genetics, biophysics time series, queueing/reliability, HMM/semi-Markov): candidate task ideas

Researcher notes, 2026-10-13. Claim labels: **verified** = I read the source text in this session; **abstract-only** = I saw only the abstract or a search summary of it; **unverified** = from memory, not checked in this session. "Simulated by me" = small numpy/scipy runs (12–30 replicates each, scripts in the session scratchpad: `missed_spikes.py`, `missed2.py`, `luria.py`, `dfe_alpha.py`, `dfe2.py`, `dfe3.py`); they are order-of-magnitude checks, not calibrations.

Bottom line up front: **no idea in this subfield cleanly passes all three escape routes for a careful agent.** These fields have spent decades building exact cancellation identities (interval jitter, adjacent-ISI ratios, successive-sweep differences, time-lapse slopes, the lineage growth identity, multistep regression), so most "hidden nuisance" designs die on route (c). Three ideas were worked in full and tested numerically. One (adaptive-substitution proportion from the site-frequency spectrum) has a strong default-attractor plus a misleading self-check and no clean band, but its reference solution is not yet shown to be feasible. One (Luria–Delbrück with heterogeneous phenotypic delay) breaks every textbook estimator by 25–75% but is a Gutenberg–Richter isomorph with a precision price on the clean band. One (missed-spike fraction under amplitude drift) **failed my own kill test** and is reported so nobody rebuilds it.

---

## Q1. Which candidates survive the escape-route audit, and how do they rank?

### Takeaway
Rank: (1) adaptive-substitution proportion α with a DFE of unstated form and class-specific ancestral misidentification; (2) Luria–Delbrück mutation rate with allele-specific phenotypic delay; (3) missed-spike fraction under amplitude drift (do not build). Only (1) has no clean subsample at all; (1) and (2) both leave a general semi-parametric model that a careful agent can find, so both are expected to break a default-following agent and are uncertain against a max-effort agent.

### Cited Findings
- Approved TB-Science tasks checked for overlap on 2026-10-13 (**verified**, folder listings only, READMEs not read): statistics = `highdim-mediation-debiasing`, `small-area-equivalence`, `symbolic-regression`; neuroscience = `eeg-erp-recovery`, `foraging-cognitive-model`, `mri-harmonization`, `qsm-reconstruction`; biology = `ambient-rna-correction`, `betalactam-multimodal-transfer`, `cell-lineage-reconstruction`, `cilia-segmentation`, `diag-chipseq`, `genomic-model-ranking`, `ont-tn-qc`, `protein-active-learning` — [statistics](https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks/mathematical-sciences/statistics); [neuroscience](https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks/life-sciences/neuroscience); [biology](https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks/life-sciences/biology)
- The interval-jitter family of spike-resampling methods is published as a conditional-inference procedure (J Neurophysiol 107:517–531, 2012) (**abstract-only**, bibliographic record plus the arXiv supplement) — [Amarasingham et al., supplement](https://arxiv.org/pdf/1111.4296)
- Monosynaptic inference from spike trains is published as resting on "a nonparametric separation of timescale principle", with the regimes where the estimators work characterised by simulation (**abstract-only**) — [Platkiewicz et al.](https://arxiv.org/abs/1909.08553)
- Burst firing makes existing spike-transmission estimators over- or under-estimate; a deconvolution of second-order spike-train statistics is the published fix (**abstract-only**) — [Spivak et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9156687)
- The population growth rate can be written exactly as an average over isolated lineages; the number of lineages needed grows exponentially with lineage duration, so the estimate converges non-monotonically (**abstract-only**) — [Levien, GrandPré & Amir 2020](https://arxiv.org/abs/2002.00019)
- Spatial subsampling biases branching-ratio estimates and a subsampling-invariant (multistep regression) estimator exists (**abstract-only**) — [Wilting & Priesemann 2018](https://arxiv.org/pdf/1608.07035)

### Inferences
**Ranking and kill tests (each ≤ 2 hours):**

1. **α from SFS + divergence (Candidate 1).** Kill test, in two directions. (i) *Reference feasibility:* build the generator (Poisson counts from closed-form integrals) and an unfolded-spectrum sieve DFE with a class-specific misidentification rate; 50 replicates × 6 DFE forms. If its worst error is above about 0.04 in α, the target is practically non-identifiable once the form is withheld: drop. (ii) *Crux survives baselines:* on the same replicates run gamma-DFE, naive asymptotic MK, asymptotic MK un-mixed with the synonymous error rate, and a folded-spectrum sieve. Each must miss at least one of the six forms by more than 1.5 × the reference's worst error in every replicate. My quick numbers say (ii) holds (errors 0.05–0.21 against 0.01–0.03 noise) and (i) is the open question (best quick remedy: bias −0.01 to −0.06).
2. **Luria–Delbrück with allele-specific delay (Candidate 2).** Kill test: 20 simulated datasets with a two-class delay; fit Lea–Coulson MLE, single-lag MLE, a properly optimised monotone (isotonic) visibility-by-clone-age model, and an oracle that knows the mixture. If the monotone model's RMSE is within 1.5 × the oracle's, the only remaining difficulty is the default attractor; then run one low-effort blind trial and drop the idea if that agent reaches for a flexible delay model unprompted.
3. **Missed-spike fraction (Candidate 3).** Already killed (see Q4): block fits of 100–300 s are within 1.5 × (RMSE) of a latent-path HMM whenever the target is identifiable, and the pooled truncated-Gaussian default is nearly unbiased there.

**Structural lesson for the report writer.** Three task shapes exist in this subfield. *Type A* (a total that needs a latent detection probability everywhere: missed spikes, missed channel events) is either easy (dense data, local fits work) or practically non-identifiable (sparse data). *Type B* (target identified by a structural constraint, nuisance latent process on overlapping time scales: the Hawkes recipe) reappears only as close variants of task #381730 (synaptic efficacy, subsampled branching ratio). *Type C* (every band of the data is biased differently and the answer is an extrapolation that a parametric family decides) is the one that survives, because the agent's own simulator uses the field's default family and its self-check then *prefers* the wrong estimator for being more precise.

### Gaps
- I did not read the READMEs of the approved tasks, only their names; `genomic-model-ranking` and `cell-lineage-reconstruction` look unrelated to Candidates 1–2 by name but this is unverified.
- Other task folders (medicine, ecology, physical/earth sciences) were not listed.
- No blind agent trial was run on any candidate.

---

## Q2. Candidate 1 — Proportion of adaptive substitutions (α) from a site-frequency spectrum when the distribution of fitness effects has an unstated form

### Takeaway
Every standard estimator of α is wrong in a different direction once the deleterious DFE is not gamma and ancestral states are mis-assigned at class-specific rates (simulated by me: gamma-DFE fit −0.17 to +0.15, naive asymptotic MK −0.05 to −0.21, folded sieve −0.08 to +0.11, against Poisson noise of 0.004–0.02), and in the agent's own gamma world the wrong estimator looks three times more precise than the robust one. The open risk is the reference: my best quick remedy still carries a bias of −0.01 to −0.06.

### Cited Findings
- Methods that infer the DFE from polymorphism "often assume a unimodal DFE" such as gamma or lognormal; if the true DFE is multimodal these can mislead. In simulations (10⁶ neutral + 10⁶ selected sites, 64 alleles, constant N, 100 replicates) the gamma model underestimated the mean fixation probability ū of new deleterious mutations "for almost all two-spike combinations", most strongly with one mode at N_e s = 0 holding < 30% of mutations and the other at weak-to-moderate effects holding > 70%; since α is computed from ū, underestimating ū inflates α. Spike/step models fixed this only partly, and the authors state ū "was not estimated with high accuracy if the models fitted were different from that simulated" (**verified**, page text; numeric biases are in figures I could not read) — [Kousathanas & Keightley 2013, Genetics 193:1197](https://pmc.ncbi.nlm.nih.gov/articles/PMC3606097)
- Real-data sensitivity: in *Mus musculus castaneus* gamma and lognormal gave α ≈ 0.29–0.30 and the best-fitting three-spike model α = 0.20; in *D. melanogaster* α ranged 0.47–0.70 across DFE models (**verified**, same source) — [Kousathanas & Keightley 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3606097)
- In the presence of slightly deleterious mutations, MK estimates of α severely underestimate adaptation, even when low-frequency polymorphisms are removed; the asymptotic extension extrapolates α(x) to derived frequency x → 1 (**abstract-only**) — [Messer & Petrov 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3666677); [preprint](https://arxiv.org/pdf/1211.0060.pdf)
- DFE-alpha estimates α by fitting the DFE at selected sites to the SFS jointly with the number of adaptive substitutions; earlier MK methods are biased downward by slightly deleterious mutations (**abstract-only**; whether the spectrum is folded was not confirmed in this session) — [Eyre-Walker & Keightley 2009](https://doi.org/10.1093/molbev/msp119)
- polyDFE: ignoring the contribution of beneficial mutations to polymorphism "leads to substantially biased estimates of the DFE and α"; the method estimates nuisance parameters for unknown demography and for "possible errors in polarizing SNPs" (**abstract-only**) — [Tataru et al. 2017, Genetics 207:1103](https://pmc.ncbi.nlm.nih.gov/articles/PMC5676230)
- Parsimony "tends to over-estimate the probability of the major allele being derived", which biases the unfolded SFS at high derived frequencies (**abstract-only**) — [Keightley & Jackson 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6012701)
- Linked selection and weakly beneficial alleles bias asymptotic MK; an ABC-MK alternative gives α = 0.135 for human coding sequence (**abstract-only**) — [Uricchio, Petrov & Enard](https://www.biorxiv.org/content/10.1101/427633v2)
- No source found that directly quantifies the bias of asymptotic MK under ancestral misidentification; the search returned only the mechanism (**gap confirmed by search**) — [search trail: MKado documentation](https://mkado.readthedocs.io/en/stable/imputed.html)

### Inferences
**1. Description.** Field: population genetics / molecular evolution; profession: population geneticist. Each dataset is a table of unfolded site-frequency counts for n = 100–200 sampled chromosomes (derived-allele count i = 1..n−1; columns: synonymous SNPs, nonsynonymous SNPs), plus the numbers of synonymous and nonsynonymous sites and of fixed differences to an outgroup (D_S, D_N). Scale: about 3×10⁵ synonymous and 2–5×10⁵ nonsynonymous SNPs (genome-wide data for one species). Output: one number, α = the fraction of nonsynonymous substitutions fixed by positive selection. Absolute tolerance about 0.04–0.06 (to be calibrated).

**2. The crux.** α = 1 − (D_S/D_N)·(L_N/L_S)·T with T = ∫ u(γ) dF(γ), u(γ) = γ/(e^γ − 1), γ = −4N_e s ≥ 0, F the DFE of non-adaptive nonsynonymous mutations. T is the limit as x → 1 of the nonsynonymous/synonymous polymorphism ratio. The field default is a gamma F (DFE-alpha, polyDFE). An agent that writes a simulator uses gamma (or another unimodal family), and on that simulator the gamma fit is unbiased with SD 0.004 while asymptotic MK has SD 0.012 and a −0.02 bias (simulated by me): its own validation tells it to prefer the parametric model. On hidden data with a multimodal DFE the same model is off by 0.08–0.17. Second layer: the standard protection against ancestral misidentification (fold the spectrum, or share one error rate across site classes) removes exactly the high-frequency information that identifies T.

**3. Escape-route audit.**
- (a) *Fully specified simulable model:* no. The sampling model (Poisson random field, constant size, free recombination) is stated, but the DFE form and the misidentification rates are not. The agent can simulate any DFE it imagines; nothing tells it which.
- (b) *Clean band:* none. Low and middle frequencies carry the slightly-deleterious bias (MK restricted to frequency > 15%: −0.17 to −0.48, simulated by me). The top classes are free of that bias but are where misidentified low-frequency variants land: with ε = 2% and n = 100 the top class holds about twice as many mis-polarised as true variants (θ·ε against θ/(n−1)). Every band is biased, in opposite directions.
- (c) *Cancellation identity:* partly exists and is the intended expert path, not a shortcut. Given the error rate, un-mixing is an exact linear inversion of each pair (i, n−i); the synonymous rate is identified from the neutral shape θ/i. But the nonsynonymous rate must be estimated from the nonsynonymous spectrum itself, jointly with the extrapolation. Folding cancels misidentification exactly but then a flexible DFE is no longer identified (folded sieve bias −0.08 to +0.11, simulated by me). **Honest flag:** an agent that keeps the spectrum unfolded, lets the two classes have their own error rates and extrapolates flexibly is on the right path; nothing forbids a strong agent from finding it.

**4. Default methods and their bias (simulated by me; α = 0.40, n = 100, about 3.1×10⁵ synonymous SNPs, 20–30 replicates per cell).**

| True DFE of deleterious mutations | gamma DFE, unfolded, no error | gamma DFE, folded, ε = 2% | sieve DFE, folded, ε = 2% | asymptotic MK, no error | asymptotic MK, ε = 2% naive | MK, freq > 15% |
|---|---|---|---|---|---|---|
| gamma (shape 0.3, mean γ 400) | +0.001 (SD 0.004) | +0.000 (0.004) | +0.021 (0.013) | −0.023 (0.012) | −0.055 (0.010) | −0.17 |
| two-spike (20% γ = 0, 80% γ = 5) | +0.078 (0.005) | +0.155 (0.006) | +0.114 (0.012) | −0.006 (0.010) | −0.091 (0.010) | −0.48 |
| bimodal (25% around γ = 1.5, 75% around γ = 300) | −0.156 (0.005) | −0.168 (0.005) | −0.079 (0.020) | −0.008 (0.022) | −0.083 (0.018) | −0.36 |
| three-spike (10% γ = 0, 30% γ = 3, 60% γ = 60) | −0.082 (0.005) | −0.095 (0.003) | +0.004 (0.018) | −0.009 (0.017) | −0.082 (0.014) | −0.37 |

With class-specific error (ε_S = 0.02, ε_N = 0.04; simulated by me, 20 replicates): naive asymptotic MK −0.11 to −0.21; asymptotic MK after un-mixing both spectra with the synonymous rate (the shared-rate default) −0.09 to −0.16.

**5. Fair expert remedy.** Keep the spectrum unfolded; estimate the synonymous misidentification rate from the neutral shape; estimate a separate nonsynonymous rate from the nonsynonymous spectrum, where the contaminant has a known shape (the mirror image of the well-observed low-frequency classes) and the true signal is smooth; then extrapolate to x → 1 with a flexible form (asymptotic MK curve, or a non-parametric DFE on a γ grid fitted to the unfolded spectrum). Published pieces: asymptotic MK (Messer & Petrov 2013), a misidentification parameter in the likelihood (polyDFE, Tataru et al. 2017), discrete/spike DFEs (Kousathanas & Keightley 2013). Fair because every piece is published and the diagnostic is in the data (after un-mixing with the synonymous rate, the nonsynonymous/synonymous ratio still turns up in the top classes). Not obvious because the two standard packages make the opposite choices (parametric DFE; one shared error rate or a folded spectrum). My quick version (joint fit of an exponential asymptotic curve and ε_N by Poisson likelihood) recovered ε_N = 0.040–0.041 (truth 0.04) and gave α bias −0.014 (two-spike), −0.022 (bimodal), −0.063 (three-spike), −0.064 (gamma), SD 0.008–0.023: better than every default, **not yet good enough for a reference** (the exponential curve is itself misspecified).

**6. Precision check.** Separation here is by bias, not by SD: defaults miss by 0.05–0.21 while sampling noise is 0.004–0.02. The misleading direction is the valuable part: in a gamma world the parametric model has SD 0.004 against 0.012 for the robust one (3 ×), so an agent ranking estimators on its own simulator picks the wrong one. A tolerance near 0.05 would exclude every default on at least one non-gamma dataset, provided the reference reaches a worst error near 0.04.

**7. Identifiability.** Under the stated model the selected spectrum is a mixture over γ of known kernels and T is the x → 1 limit of the ratio; with n = 100–200 the top observed classes sit at x = 0.99–0.995. For deleterious-only F each kernel ratio is decreasing and convex in x, which bounds the extrapolation (my derivation, not a cited theorem). The error-free asymptotic fit was within −0.004 to −0.026 of the truth in all four forms (simulated by me), which is the empirical evidence that the unfolded spectrum identifies T. **Not identifiable** if any of these is added: unknown demography with free per-class distortion factors together with unknown error rates and an unknown-form DFE; weakly beneficial mutations segregating in the sample. The instruction must therefore state constant population size and that adaptive mutations do not contribute to polymorphism.

**8. Ground truth and simulation recipe.** Truth by construction: α is computed analytically from the planted F and the planted adaptive substitution count. Recipe: θ_S = 4N_e μ L_S (about 6×10⁴ for 3×10⁵ SNPs at n = 100); synonymous counts Poisson(θ_S/i); nonsynonymous counts Poisson(θ_N ∫ K_i(γ) dF(γ)) with K_i(γ) = (n/(i(n−i)))·E_{x~Beta(i, n−i)}[e^{−γx}(1−e^{−γ(1−x)})/(1−e^{−γ})] (the Sawyer–Hartl Poisson random field form, **unverified**, from memory); D_S ~ Poisson(θ_S λ), D_N ~ Poisson(θ_N λ T/(1−α)); then flip each SNP's polarity with probability ε_S or ε_N (0–4%). Vary across the six hidden sets: DFE form (gamma, lognormal plus a neutral class, two-spike, bimodal, three-spike), α (0.1–0.6), n, the two error rates. Literature anchors for realism: α 0.47–0.70 in *Drosophila*, 0.20–0.30 in mouse (Kousathanas & Keightley 2013, verified above).

**9. Instruction states / withholds.** States: the sampling model and its formula conventions (scaling of γ, constant size, independent sites), that adaptive substitutions do not appear as polymorphism, that non-adaptive nonsynonymous mutations are neutral or deleterious with effects drawn from a distribution "whose form is not given", that ancestral states are inferred with error "at rates that are not given", the definition of α, the tolerance. Withholds: the DFE form; the error rates and the fact that they differ between site classes.

**10. Novelty.** No approved TB-Science task name suggests an MK/DFE task (names verified, contents not). Public tools exist (DFE-alpha, polyDFE, asymptoticMK, fastDFE) but none combines a non-parametric DFE with class-specific misidentification, to my knowledge (**unverified**).

**11. Risks.** (i) Reference feasibility, the main one: my quick remedy is biased up to −0.06; if no estimator reaches about 0.04 for arbitrary F, the task is unfair. (ii) On a gamma-truth dataset the default is the best estimator, so all six hidden sets would need to stress non-gamma forms, which a reviewer could call adversarial. (iii) A careful agent told "form not given" may test several DFE shapes on its own simulator, see gamma break, and switch to a flexible model: the idea then catches only default-followers. (iv) Withholding that the two error rates differ may be read as a hidden convention rather than hidden structure. (v) Whether polyDFE really shares one misidentification rate across classes is from memory (**unverified**). (vi) Data are tiny (two tables), which is realistic for this field but looks unlike the author's other tasks.

**12. Scores (1–5).** Self-simulation resistance 3–4; no clean subsample 4; fairness 3; real-workflow realism 5; buildability 4 (generator trivial, reference uncertain); novelty 4.

### Gaps
- No published quantification of asymptotic-MK bias under ancestral misidentification was found; the −0.05 to −0.21 figures are mine.
- Hernandez, Williamson & Bustamante (2007) on context-dependent ancestral misidentification, Haller & Messer (2017) asymptoticMK, Sawyer & Hartl (1992) and Eyre-Walker, Woolfit & Phelps (2006) were not opened in this session; treat as unverified.
- The numeric biases in Kousathanas & Keightley's figures 2–4 were not readable; only the text statements are verified.
- My sieve fits used a fixed γ grid and plain EM/L-BFGS; part of the folded-sieve bias may be optimiser behaviour on a flat likelihood rather than strict non-identifiability.

---

## Q3. Candidate 2 — Luria–Delbrück mutation rate when phenotypic expression is delayed by an allele-specific, unstated amount

### Takeaway
With a 2-generation delay the classical maximum-likelihood estimate of the expected number of mutations is 0.37 × the truth and the P0 method 0.25 × (simulated by me); the textbook single-lag model is unbiased on its own simulations but −25% when half the mutations have no delay and half a 3-generation delay. A monotone visibility-by-clone-age model fixes this at the cost of noise, and the jackpot tail is a clean band whose generous use doubles the SD: this is a Gutenberg–Richter isomorph with a price on the safe cut.

### Cited Findings
- Three delay mechanisms are modelled: effective polyploidy, dilution of sensitive target molecules, accumulation of resistance-enhancing molecules. Dilution makes fluctuation tests underestimate the mutation probability: with n = 16 molecules a no-delay model needed μ ≈ 8×10⁻⁷ to match data generated at 10⁻⁷, and about n ≈ 30 would reproduce the 9.5-fold sequencing-versus-fluctuation gap of Lee et al.; the estimator was maximum likelihood as implemented in `flan` (**verified**, first 100k characters of the page) — [Carballo-Pacheco et al. 2020, PLoS Comput Biol](https://pmc.ncbi.nlm.nih.gov/articles/PMC7307788/)
- Under dilution the mutant-count distribution has more zero-mutant cultures and fewer intermediate counts; jackpots are barely affected and the tail still scales roughly as x⁻¹. The authors say the effect could in principle be detected from the distribution but is "subtle, requiring many replicate experiments", call for automated methods with far more than the usual < 100 replicates, and offer no correction method (**verified**, same source) — [Carballo-Pacheco et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7307788/)
- Delay lengths: polyploidy with 4–8 chromosome copies about 2–3 generations; dilution about log₂ n generations, about 5 for n ≈ 500 (gyrase) (**verified**, same source) — [Carballo-Pacheco et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7307788/)
- Effective polyploidy does not change the distribution of mutant numbers observed in fluctuation tests; the per-copy rate is estimated accurately for recessive mutations (**abstract-only**, search summary of the companion paper) — [Sun et al. 2018, PLoS Biol](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5839593/)
- Division-time distribution: applying the exponential-lifetime (classical) model when lifetimes are not exponential biases the mean number of mutations only slightly (relative bias under 5%; Table 1 biases of about 1–2% at α = 4 and 8) but overestimates relative fitness by 10–30%; the P0 method depends on neither fitness nor the division-time law but works only for a mean number of mutations of about 2 or less (**verified**, first 100k characters) — [Ycart 2013, PLoS ONE 8:e80958](https://pmc.ncbi.nlm.nih.gov/articles/PMC3857183/)
- Fluctuation-test rates in *E. coli* of 0.33×10⁻¹⁰ (Rif^R) and 0.21×10⁻¹⁰ (Nal^R) per nucleotide per generation against a sequencing-based rate near 2.2×10⁻¹⁰ (**abstract-only**, secondary: BioNumbers entries citing the paper) — [Lee et al. 2012, PNAS 109:E2774](https://pmc.ncbi.nlm.nih.gov/articles/PMC3478608)
- Maximum likelihood for the two-parameter Luria–Delbrück model becomes numerically unstable when the sample maximum is large; generating-function estimators are the proposed robust alternative (**abstract-only**) — [Hamon & Ycart 2012](https://arxiv.org/pdf/1203.3422.pdf)

### Inferences
**1. Description.** Field: microbial genetics / experimental evolution; profession: microbial geneticist or statistician analysing fluctuation assays. Each dataset is the mutant colony count of C parallel cultures (C about 1,000–4,000, i.e. several 384-well plates), with the final cell number per culture. Output: the mutation probability per division (or log₁₀ of it). Tolerance on the log scale.

**2. The crux.** The instruction says expression of the mutant phenotype may be delayed and that the delay can differ between mutations, form not given. The agent models one delay (the classical treatment: clones younger than the delay are invisible), simulates that model, and finds its estimator unbiased (+0.02 in ln m, simulated by me). The hidden truth is a mixture (for example dominant alleles with no delay and recessive ones with 3–4 generations), on which the single-lag model is −0.28 in ln m (−25%). The misfit is discoverable from the data by a likelihood comparison of delay structures, but not from any simulation the agent writes around its own guess.

**3. Escape-route audit.**
- (a) Not fully specified: the delay distribution is withheld.
- (b) **A clean band exists: flag.** Clones older than the longest delay are fully visible, so the upper tail of the count distribution follows the delay-free law (cited above: tail still ~ x⁻¹). A model that leaves visibility free for young clones and fixes it at 1 beyond a generous age is unbiased. Price (simulated by me, C = 1,000, m = 4): SD of ln m̂ 0.16–0.22 with six free generations against 0.06–0.09 with three, i.e. about 2–2.5 ×. If the visibility saturates slowly (I tried v = 1 − u^0.5) no practical band is clean and the three-generation model is −0.20; the instruction would have to bound the delay for the target to be identifiable in practice.
- (c) No cancellation identity: P0 is the classical model-free statistic and the delay breaks it exactly (it estimates m × the visible fraction).

**4. Defaults and their bias (simulated by me; m = 4, C = 1,000, 12 replicates; mean and SD of ln(m̂/m)).**

| Truth | P0 method | Lea–Coulson MLE (no delay) | single-lag MLE | monotone step visibility, 3 generations free | same, 6 generations free |
|---|---|---|---|---|---|
| fixed 2-generation delay | −1.38 (0.05) | −1.00 (0.06) | +0.02 (0.08) | +0.04 (0.06) | +0.12 (0.16) |
| half no delay, half 3 generations | −0.57 (0.03) | −0.48 (0.02) | −0.28 (0.06) | −0.01 (0.09) | +0.09 (0.19) |
| slowly saturating v = 1 − u^0.5 | −1.09 (0.02) | −0.88 (0.03) | −0.40 (0.08) | −0.20 (0.10) | −0.02 (0.23) |

The six-generation fits used Nelder–Mead in seven dimensions and are partly optimiser-limited; a proper isotonic fit may do better, which would weaken the idea.

**5. Fair expert remedy.** Write the visible mutant count as a compound Poisson sum over clones with intensity m·v(u) du, u = exp(−growth rate × clone age) uniform on (0, 1), clone size geometric with parameter u (Lea–Coulson when v ≡ 1); the probability mass function follows from the Panjer recursion; estimate m jointly with a monotone v, or with a small mixture of delays chosen by likelihood/BIC. Derivable from the classical clone-size law (Lea & Coulson 1949; delay as in Armitage 1952 and Koch 1982, all **unverified**, from memory). Fair because the published mechanism papers say the distribution shows the delay given enough replicates; not obvious because every package fits the no-delay law and the textbook delay is a single number.

**6. Precision check.** Reference-type model (tight, correct structure): SD about 0.06–0.09 in ln m at C = 1,000. Crude-robust (generous tail): 0.16–0.22, about 2–2.5 ×. Biased defaults: −0.28 to −1.4. With six datasets all required, a 2 × SD gap makes the generous model fail often but not always (my rough normal-approximation estimate: it passes all six about 10–25% of the time at a tolerance of 2.6 reference SDs), so the precision wall alone is not decisive.

**7. Identifiability.** m is the coefficient of the 1/k tail of the clone-size law, which the delay does not touch provided the delay is bounded; the instruction must state the bound in generations. With mutant relative fitness also unknown the tail exponent becomes 1/fitness and both are identified from the tail jointly (Mandelbrot–Koch form, **unverified**, from memory), at a further cost in precision for every method.

**8. Ground truth and recipe.** Planted m = μ N_t (0.5–10 per culture; mutation probabilities 10⁻¹⁰–10⁻⁸ per division for resistance markers and N_t about 10⁸–10⁹: **unverified** typical values). Per culture: Poisson(m) mutations; each with u ~ Uniform(0, 1); a delay class drawn from the hidden mixture (0–5 generations, per the cited mechanism ranges); the clone is visible if its age exceeds its delay; size ~ Geometric(u). Truth is μ by construction. Division times could be made non-exponential for realism: the cited bias on m is under 5%, inside any fair tolerance.

**9. Instruction states / withholds.** States: growth model, plating of the whole culture, that mutants grow like non-mutants (or a single unknown relative fitness), that expression may be delayed by at most G generations and that the delay may differ between mutations with a form not given, the tolerance. Withholds: the delay distribution.

**10. Novelty.** No approved task resembles it by name. `flan` and rSalvador implement the no-delay likelihoods; I found no public tool for heterogeneous delay (**unverified** beyond the cited statement that no correction method is offered).

**11. Risks.** (i) Isomorphic to the failed b-value pattern: "above the longest delay the law is exact". The only difference is the 2 × price of a generous cut. (ii) A careful agent that fits a monotone visibility model passes; the idea then breaks only default-followers. (iii) Realism of C ≥ 1,000 cultures (the mechanism paper asks for exactly this, but routine assays use < 100). (iv) In the idealised recessive-polyploidy case the delay is invisible in the data and the estimand is the per-copy rate: the instruction must define the rate so that this case is not a trap.

**12. Scores (1–5).** Self-simulation resistance 3; no clean subsample 2; fairness 4; real-workflow realism 3; buildability 5; novelty 5.

### Gaps
- Zheng's treatment of phenotypic lag in rSalvador, Koch (1982), Armitage (1952) and Boe et al. (1994) were not opened; the search returned only a thesis-repository summary whose authorship I could not confirm.
- The partial-visibility structure of the real dilution mechanism (cells of one clone becoming resistant in different generations) was not simulated; my simulations use all-or-none visibility per clone.
- Lee et al.'s own discussion of the fluctuation-versus-sequencing gap was not read.

---

## Q4. Candidate 3 — Fraction of spikes missed by a detection threshold when the unit's amplitude drifts (tested, not recommended)

### Takeaway
This idea fails the kill test: the pooled truncated-Gaussian default is almost unbiased whenever the spike-weighted amplitude distribution is near Gaussian (bias −0.002 to −0.017), the best block length (100–300 s) matches a latent-path HMM (SD 0.009–0.034 against 0.011–0.040), and in the one form where the default fails (brief deep dips, bias −0.06) no estimator I tried was accurate, which points to practical non-identifiability.

### Cited Findings
- The amplitude-cutoff quality metric estimates the fraction of missing spikes from the amplitude histogram, was inspired by Hill et al. and adapted from the Allen Institute's code; it "works best when the amplitude distribution is symmetric and has a single peak", these assumptions "likely do not hold if there is substantial drift", and the suggested workaround is to compute it on chunks of the recording (**verified**, documentation text via search extract) — [SpikeInterface: amplitude cutoff](https://spikeinterface.readthedocs.io/en/latest/modules/qualitymetrics/amplitude_cutoff.html)
- The IBL noise-cutoff metric was introduced to avoid the Gaussian assumption; it compares low-amplitude bins with high-amplitude bins and is suggested for unimodal amplitude histograms (**verified**, documentation text via search extract) — [SpikeInterface: noise cutoff](https://spikeinterface.readthedocs.io/en/0.103.1/modules/qualitymetrics/noise_cutoff.html)
- Source paper for the metric: Hill, Mehta & Kleinfeld, J Neurosci 31(24):8699–8705, 2011 (**abstract-only**: bibliographic record confirmed, the PDF could not be parsed, so the exact Gaussian-fit procedure is not verified) — [Hill et al. 2011](https://neurophysics.ucsd.edu/publications/8699.full.pdf)
- Extracellular spike amplitude tracks intracellular action-potential amplitude and depends on network state (**abstract-only**; the specific claim that amplitude falls within bursts was not confirmed) — [Henze et al. 2000](https://research-explorer.ista.ac.at/record/3532)

### Inferences
**1. Description.** Field: extracellular electrophysiology; profession: computational neuroscientist / electrophysiologist running spike-sorting quality control. Data: one hour of detected spike times and amplitudes for a unit, with the detection threshold. Each spike's amplitude is Gaussian around a mean that drifts in time with an unstated form; the firing rate also varies. Output: the fraction of the unit's spikes that fell below threshold.

**2. Intended crux.** The target is a Horvitz–Thompson total: every epoch, including those where the unit sits near threshold, needs its own detection probability, so no clean window can substitute. The hoped-for failure was the pooled Gaussian fit (the field default) and block fits with too few spikes.

**3. Escape-route audit.** (a) Not fully specified. (b) No clean window for the *total* if the rate varies; but see the result below. (c) **An exact cancellation exists that I had not anticipated:** the missed fraction depends only on the spike-weighted marginal distribution of amplitude. If drift is a stationary Gaussian process, or the log-rate is linear in amplitude, that marginal is Gaussian and the pooled truncated-Gaussian fit is exactly right whatever the temporal structure.

**4–6. Numbers (simulated by me; threshold 0, amplitude noise SD 1, one hour at 2–3 Hz; error in the missed fraction).**

| Drift form (true missed fraction) | pooled truncated Gaussian | blocks 10 s | blocks 30 s | blocks 100 s | blocks 300 s | HMM, posterior mean of 1/p | HMM, plug-in |
|---|---|---|---|---|---|---|---|
| regime jumps + OU(10 s), 2 Hz, 30 reps (0.21) | −0.002 (SD 0.042) | +0.45 | +0.07 (0.16) | +0.011 (0.031) | +0.008 (0.038) | +0.009 (0.023) | −0.018 (0.013) |
| OU only, 2 Hz, 30 reps (0.21) | +0.003 (0.015) | +0.42 | +0.016 (0.022) | +0.004 (0.016) | +0.001 (0.015) | +0.028 (0.030) | −0.018 (0.025) |
| regime jumps + OU, 0.7 Hz, 30 reps (0.24) | −0.009 (0.050) | +0.74 | +0.24 (0.28) | +0.005 (0.034) | −0.006 (0.038) | +0.035 (0.052) | −0.016 (0.040) |
| rate coupled to amplitude, 2 Hz, 30 reps (0.15) | −0.010 (0.038) | +0.73 | +0.27 | +0.06 (0.15) | +0.006 (0.022) | +0.035 (0.070) | −0.008 (0.026) |
| linear ramp + OU, 3 Hz, 12 reps (0.16) | −0.013 (0.010) | +0.23 | +0.009 (0.017) | −0.002 (0.009) | −0.003 (0.014) | −0.003 (0.016) | −0.014 (0.011) |
| brief deep dips (8 s every 40 s), 3 Hz, 12 reps (0.13) | −0.059 (0.010) | +0.23 | −0.058 | −0.058 | −0.059 | +0.066 (0.105) | −0.028 (0.039) |

Short blocks blow up (the truncated-normal likelihood has no finite maximum for some small samples: an incidental-parameter effect), but a sensible block length is about as good as integrating the latent path out. In RMSE the best block length is 1.0–1.45 × the better HMM variant in the first five rows, and the pooled default ranges from half the HMM's RMSE (OU only) to 1.9 × (regime jumps, where an hour holds too few regimes for the marginal to look Gaussian). That is below the 2 × the brief asks for, and my HMM is a quick one (fixed hyper-parameter grid, partial likelihood), so a tuned version could move these ratios somewhat in either direction.

**7. Identifiability.** Fine when each amplitude-correlation time holds tens of detected spikes; doubtful when it holds a handful (the dips case: about 7 detected spikes per dip), which is exactly the regime where the default fails.

**8–9. Recipe and instruction.** As in the table header; the instruction would state the Gaussian amplitude noise, the threshold and that mean amplitude and rate vary in time with forms not given.

**10. Novelty.** No overlap with approved tasks by name.

**11. Risks.** Realised: too easy where identifiable, uncalibratable where hard. Also the drift is in plain sight in an amplitude-versus-time plot, so nothing is hidden from the agent's diagnostics.

**12. Scores (1–5).** Self-simulation resistance 1–2; no clean subsample 3; fairness 3; realism 4; buildability 4; novelty 4. **Verdict: drop.**

### Gaps
- A two-state (dip/no-dip) model fitted to the dips form was not tried; it might be accurate, but with about 7 detected spikes per dip I expect it to be imprecise.
- History-dependent amplitude (attenuation within bursts) would make the local amplitude law non-Gaussian and the missed spikes missing-not-at-random; I judged it non-identifiable without a stated burst model and did not simulate it.

---

## Q5. Considered and rejected (idea → what kills it)

### Takeaway
About thirty further ideas from the brief's starting list and the surrounding literature were audited; almost all die on an exact identity the field already uses (route c), a clean band (route b), a small menu covered by one general model (route a), or non-identifiability once the form is withheld.

### Cited Findings
- Eleven smFRET kinetics tools were compared on simulated and experimental trajectories with noise, model complexity, non-equilibrium dynamics and kinetic heterogeneity; a 2024 Matters Arising questions the benchmark's statistical foundation (**abstract-only**) — [Götz et al. 2022](https://pubmed.ncbi.nlm.nih.gov/36104339/); [Saurabh, Xu & Pressé 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11061128/)
- The exact missed-event theory gives joint distributions of adjacent apparent open and shut times and hence the likelihood of a whole single-channel record for fitting a postulated mechanism (HJCFIT) (**abstract-only**) — [Colquhoun, Hawkes & Srodzinski 1996](https://onemol.org.uk/Colquhoun-Hawkes-Srodzinski%201996-ocr.pdf); [Colquhoun, Hatton & Hawkes 2003](https://onemol.org.uk/c-hatton-hawkes-03.pdf)
- Jitter, timescale separation, deconvolution, the lineage identity and the subsampling-invariant estimator: see the citations under Q1.
- Effective polyploidy leaves the mutant-count distribution unchanged, and the division-time law moves the mean number of mutations by under 5%: see the citations under Q3.

### Inferences
One line each. Citations not listed above are from memory and **unverified**.

*Spike trains*
1. Synchrony or monosynaptic efficacy under slow common rate fluctuations (Brody 1999; Kass, Kelly & Loh 2011) → (c): interval jitter is an exact conditional-inference identity when the nuisance is slower than the jitter window; mirror-lag subtraction cancels symmetric common input; without timescale separation the target is not identifiable. Also a close variant of task #381730 (a cross-branching ratio with a latent common drive).
2. Spike-transmission gain with presynaptic bursts → (c): deconvolution by the presynaptic autocorrelogram; with short-term plasticity a GLM with interval-binned coupling is the general model (a).
3. Subsampled branching ratio / intrinsic timescale with non-stationary drive → close variant of #381730; with drive and reverberation both exponential the autocorrelation cannot say which timescale is which.
4. Fano factor or gain-variance decomposition (Goris et al. 2014; Churchland et al. 2011) → (c): covariance between different trials, or the variance-versus-mean regression across conditions, removes point-process noise exactly.
5. Intrinsic irregularity (gamma shape, CV) under rate fluctuation → (c): local measures built on ratios of adjacent intervals (CV2, LV) cancel slow rates; with fast rates not identifiable.
6. Intrinsic timescale from binned-count autocorrelation → (a) fully simulable finite-sample bias, and lags ≥ 1 are already cross-products (c).
7. Spike-count noise correlation with slow drift → (c): successive-trial differencing.
8. Contamination from refractory-period violations → not identifiable (one versus many contaminating units give different formulas; rate co-modulation of unknown form).
9. Missed-spike fraction under drift → see Q4.

*Ion channels and single molecules*
10. Dwell times with missed events and unknown topology → (a): a finite menu of aggregated Markov models, covered by a canonical general model with the missed-event likelihood; hard to implement, not hidden. The true mean open time is an extrapolation below the resolution.
11. Fractal / power-law gating → target not identifiable (depends on a cutoff below the resolution).
12. Non-stationary noise analysis (unitary current, channel number) with rundown → (c): differences of successive sweeps (Heinemann & Conti 1992); unitary current from the initial slope (b); channel number not identifiable under shared modulation.
13. Number of channels under shared slow modulation → window fits work when modulation is slow; not identifiable when fast; integer target.
14. Quantal analysis with non-uniform release probability → quantal size from the low-probability band (b); number of sites not identifiable.
15. smFRET / HMM kinetics with camera blur → (a) fully specified two-state blur models exist; state occupancy is an exact linear identity of the mean signal (c).
16. HMM with non-geometric dwell times → an explicit-duration HMM with a free dwell distribution covers every form (a).
17. Residence time with photobleaching → (c): time-lapse slope identity or a control dye.
18. Binding observed through a blinking dye → (c): autocorrelations multiply, divide by a control; without a control not identifiable.
19. Bell–Evans force spectroscopy with bond heterogeneity → (c): the shift of any rupture-force quantile with log loading rate cancels a multiplicative frailty; heterogeneity in the barrier distance leaves the target undefined.
20. Population growth rate from mother-machine lineages with correlated generation times → (c): the exact lineage identity.
21. Dead-time correction with unknown dead-time type → two-item menu (a); live-time (at-risk) estimators.
22. Fluorescence correlation with afterpulsing; antibunching with blinking → (c) two-detector cross-correlation; (b) lag bands.
23. Pulsar braking index under red timing noise → every linear estimator is unbiased, only efficiency differs, and one pulsar is one noise realisation: no bias mechanism.

*Population and statistical genetics*
24. Demography from the SFS → not identifiable in general (Myers et al. 2008); identifiable piecewise models (Bhaskar & Song 2014) are fully simulable (a).
25. Temporal effective size with sampling noise → (c): covariance of successive allele-frequency changes; with linked selection of unknown form not identifiable.
26. LD-based effective size with unmapped physical linkage → (a)+(b): cluster loci into linkage groups, use unlinked pairs.
27. θ with sequencing errors → (b): drop singletons.
28. Mutation rate from IBD segments with genotype error → (c): regression on segment age; three-way IBD.
29. Barcode-lineage fitness with rising mean fitness → (b): the neutral majority gives the mean-fitness path.
30. Luria–Delbrück with unknown division-time law, or with polyploidy as the "delay" → bias under 5% / no change to the distribution (cited under Q3).

*Queueing and reliability*
31. Power-law recurrent-event process with unit frailty → (c): conditional likelihood given each unit's count.
32. Patience/abandonment times, retrials, remaining-fault counts → not identifiable under dependence or heterogeneity of unknown form.

### Gaps
- The kinSoftChallenge full text (which rate regimes made tools disagree) was not read.
- Items marked unverified above (Brody 1999; Kass, Kelly & Loh 2011; Goris et al. 2014; Churchland et al. 2011; Heinemann & Conti 1992; Myers et al. 2008; Bhaskar & Song 2014 and the other uncited names) were recalled, not opened; the rejection arguments are my own derivations and should be read as such.
- I did not find a candidate in queueing/reliability or in semi-Markov models that reaches the stage of a worked template; that part of the scope is covered only by the rejection list.
