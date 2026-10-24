# Task #393545 — PROJECT_LOG

The platform id #393545 held three earlier tasks that the author deleted from the repository before or after upload
(animal-bout HSMM, amr-composite-effective-conductivity, employment-state-dependence panel; last deletion commit
ee4eee9, 2026-10-24). The id is reused; nothing of those tasks (design, generator, estimator, instruction) is reused.

## 1. Brief (2026-10-24)

Author's brief: study the approved public task
`tasks/mathematical-sciences/applied-mathematics/koopman-mfg-id` (harbor-framework/terminal-bench-science) as
inspiration only, then build a materially harder, original, PhD-level task in mathematical-sciences (statistics,
applied-mathematics or operations-research): a program graded on 4-6 held-out datasets, ground truth independent of
the oracle, deterministic verification, every tolerance stated and justified by an exact calibration rule, an
Identifiability paragraph, the evidence budget of `docs/EVIDENCE_BUDGET.md` (README of about 40-90 lines; science
controls computed once and graded in the verifier image by replay; live runs only for the reference and the cheap
probes; no local Harbor runs), the strongest practical generic method as a control, the exact phrase "Not run:
trials", no model or blind trials, never the rejected tasks #382828, #382838, #392871. Fresh-seed replicates and
profile scans are skipped unless the data show weak identification.

What the reference task does (README read from `dev/shared/repo_audit/readmes/`): from noisy equilibrium trajectories
of a two-dimensional mean field game it identifies a parametric drift, a nonparametric residual field, a sensor field
shared by two channels and the incentives (inverse optimal control), builds a controlled Koopman generator and
predicts three held-out equilibria; eight hard-AND gates on parameters, fields, PDE residuals and the held-out
equilibria. Principle taken from it (principle only): **behaviour observed in one regime is the output of an
optimisation; predicting behaviour in a regime never observed requires recovering the primitives of that
optimisation, not the behaviour itself.** Everything else differs (see section 3).

## 2. Design history (prototypes in `dev/task-393545/proto/`)

The question was which structure makes the natural methods fail **by a wide margin** while a correct method stays
precise. Measured, not assumed (N = 3000 vans, 72 months unless stated; errors = estimate - truth of the relative
change of the long-run replacement rate):

1. **Fleet replacement with an announced temporary bonus (dynamic discrete choice).** Population pseudo-true fits
   (`exp1_beta.py`, `exp2_het.py`, `exp3_cf.py`): with the bonus window in the data, a wrong discount factor moves the
   permanent-bonus effect by only 0.01-0.05 (the window pins the euro scale); a homogeneous model under a two-point
   cost mixture misses by 0.03-0.08; a myopic or reduced-form model gets the sign of a targeted scheme wrong (truth
   -0.12..-0.18, prediction ~0). Finite-sample fits with exact gradients (`ddcfit.py`, gradient checked against
   finite differences to 1e-6; `run3.py`-`run7.py`, four candidate truths): the reference (16-point cost grid,
   free monotone keep cost, beta and sigma free) errs 0.002-0.02; one-cost (homogeneous) 0.003-0.118; fixed beta
   0.95/0.99 0.001-0.053; quadratic keep cost 0.003-0.077 (sharp-step costs); surprise (programme unannounced)
   0.002-0.16; two free cost points 0.002-0.028; myopic 0.11-0.21 and wrong signs. A candidate truth with a bonus
   close to the cheapest vans' cost (R - b = 100 EUR) made even the reference miss by 0.43: ill-conditioned,
   dropped (generated costs >= 320 EUR, scheme bonuses <= 200 EUR).
2. **Intermittent tread records** (tread seen only at inspections and removals; `run6.py`): interpolating the tread
   moved the counterfactual by only 0.003-0.010, so it is not a crux; dropped (the log is monthly and complete).
3. **Alternative targets** (`run5.py`, `run7.py`): the long-run share of months below 3 mm and the net 24-month
   effect of a new temporary programme had the same signal-to-noise as the permanent-scheme changes; not used.
4. **Pivot candidate, proximal causal inference** (`prox1.py`, `prox2.py`: binary treatment, two negative-control
   proxies, nonlinear confounding): the ATE is so robust that even the textbook linear proximal 2SLS lands within
   0.01-0.09 and sieve variants scatter by 0.05; a careful agent who recognises the proximal set-up passes. Dropped.

Decision: the dynamic-choice design, with the hidden fleets built so that every claimed shortcut fails clearly on
at least one of them (wide cost dispersion: one cost; beta far from 0.95 / 0.99: fixed beta; sharp keep-cost step:
quadratic; long announcement lead: surprise), and two scored changes (a scheme paying every replacement; a scheme
paying only below a tread level, where waiting to qualify makes the true change negative).

## 3. Similarity check (official repository, 71 approved tasks, index of 2026-10-24 in `dev/shared/repo_audit/`)

Nearest candidates and why this task is materially distinct:

- `koopman-mfg-id` (applied-mathematics, the inspiration): inverse mean field game on a continuous 2-D state with
  HJB-Fokker-Planck PDEs, a Koopman generator, gauge-fixed residual and sensor fields; outputs fields, parameter
  blocks and three predicted equilibria; eight gates on parameters, field errors and PDE residuals. Here: a
  single-agent discrete Markov decision process per van (no game, no PDE, no Koopman operator, no fields), a monthly
  panel of discrete choices, identification of a discount factor through anticipation of an announced programme and
  of an unspecified cost-mixing law through within-van histories; output two scalars (counterfactual long-run
  changes) graded by absolute error. Different research question, data, deliverable, scored quantity, pass rule,
  generator, oracle and instruction.
- `foraging-cognitive-model` (neuroscience): fits a learning model to animal choices and predicts held-out choices
  by likelihood; no optimisation primitives, no counterfactual policy, no discount-factor identification.
- Operations-research tasks (`noisy-blackbox-optimization`, `energy-routing`, `linked-cell-suppression`,
  `certified-sparse-regression`, `regularized-game-proof`): optimisation and certification; none estimates the
  primitives of observed decisions.
- Statistics tasks (`highdim-mediation-debiasing`, `small-area-equivalence`, `symbolic-regression`): causal
  mediation, small-area estimation, regression discovery; no dynamic choice, no policy counterfactual.
- `hysteretic-aquifer-control`, `reactor-safety-control`, `tamp-skill-planning`: control or planning by the agent
  itself, not inference of someone else's objective.

No approved task estimates a dynamic discrete-choice (inverse dynamic programming) model, a discount factor or a
replacement-subsidy counterfactual (keyword search of all 71 READMEs for "discount factor", "Bellman", "dynamic
discrete", "inverse reinforcement", "counterfactual", "dynamic programming": no match in this sense). Within this
repository no task uses dynamic discrete choice; only the verifier scaffold (isolation, network filter, package
allowlist, contract, reward handling) is copied, from #393534 (current scaffold, passes every make_upload rule).

## 4. Final design (2026-10-24)

A fleet of delivery vans, one operator per van, monthly records of tread depth (8.0 to 1.6 mm in 0.2 mm states) and
replacement. Each month the operator keeps (cost c(y), common, non-increasing, c(8.0) = 0, at most 400 EUR) or
replaces (van-specific R_i in [300, 1500] EUR, unspecified mixing law, minus any bonus); replacement mandatory at
1.6 mm; Gumbel taste shocks with unknown scale sigma; unknown common discount factor beta in [0.90, 0.995]; wear loss
0.0-1.0 mm a month, unknown law. One temporary trade-in programme per dataset (bonus, eligibility tread, months,
announcement month; operators knew it for certain from the announcement); steady state at month 1. Scored: for the
two permanent schemes of schemes.json (scheme 1 pays every replacement, scheme 2 only below a tread level), the
relative change of the fleet's long-run replacement rate (average over the dataset's vans of each van's long-run
fraction of months with a replacement). Truth computed exactly from every van's own R_i (Newton fixed point checked
against value iteration, stationary distribution of the controlled chain) in tests/generate_data.py.

Files: environment/data/dataset_{1,2,3}/{log.csv, programme.json, schemes.json} (3,500-4,000 vans, 84 months);
tests/data/hidden_{1..6}/hidden_{log.csv, programme.json, schemes.json} and tests/data/ground_truth.json.
Hidden forms vary: three-point, lognormal, bimodal, uniform, gamma and two-point cost laws; logistic, power, step +
quadratic and double-logistic keep costs; beta 0.935-0.99; sigma 30-55; targeted and untargeted programmes with
announcement leads of 3-6 months; scheme 2 thresholds 2.4-3.0 mm.

Reference (solution/estimate.py) and comparator (solution/evidence/comparator.py): see README. Both exact-gradient
codes were checked against central finite differences (reference 8e-5 relative, comparator 7e-8). The comparator
crashed once (hidden_1: an L-BFGS trial point overflowed the spline costs and the stationary-distribution solve
failed); it now clips the spline exponent at +-30 and returns a large finite value at such points; every comparator
fit was re-run with the final code (hidden_2 reproduced the earlier estimate bit for bit).

## 5. Calibration and controls (2026-10-24)

- All fits run once on the author's laptop (4 parallel streams, Windows venv, numpy 1.26.4 / scipy 1.13.1), each record
  stamped with the SHA-256 of the dataset's log taken BEFORE the fit (solution/evidence/fits.jsonl; 63 records).
- Reference errors (estimate - truth), hidden_1..6: change_1 +0.0074 -0.0062 -0.0026 +0.0013 -0.0151 +0.0143;
  change_2 +0.0018 +0.0012 +0.0002 +0.0003 -0.0014 +0.0034; 184-726 s per fit with four fits sharing the CPU.
- Comparator (three-component logit-normal cost law): change_1 -0.0094 -0.0062 -0.0105 +0.0004 -0.0099 +0.0002;
  change_2 -0.0030 +0.0013 -0.0071 -0.0006 -0.0011 -0.0023. The first comparator had TWO components and missed
  hidden_1 (three cost levels) by -0.049: a k-point law needs k components (HARDENING lesson 6 of #393545 v4); it was
  extended to three components and every comparator fit re-run (superseded records in dev/.../superseded/).
- Tolerance rule (one rule, both constants): smallest multiple of 0.005 >= 1.2 x the largest |error| of the two
  correct methods: change_1 1.2 x 0.01506 (ref, hidden_5) = 0.01808 -> 0.020; change_2 1.2 x 0.00706 (comparator,
  hidden_3) = 0.00847 -> 0.010 (solution/evidence/calibration_table.txt).
- Science controls at these bounds (failed checks of 12 accuracy checks): myopic 11, reduced_form_6 12,
  reduced_form_10 11 (wrong sign of change_2 everywhere), one_cost 4 (up to 3.1 x the bound, hidden_6), quadratic_cost
  2 (up to 2.45 x, hidden_5). Not cruxes (computed, not graded, disclosed in the README): beta fixed at 0.95 (0
  failed; worst 0.016 / 0.0093), beta fixed at 0.99 (2 failed; worst 0.034), programme treated as unannounced (0
  failed; worst 0.017 / 0.0054). With the programme in the data the discount factor and the announcement timing are
  second-order, so the README no longer claims them; this was learned from the controls, not assumed.
- Identifiability trigger (author's 2026-10-24 rule: check only when the data show weak identification): on hidden_5
  both correct methods erred in the same direction (-0.015 / -0.010 on change_1) and its anticipation dip is the
  weakest (0.092 -> 0.077). Two cheap checks: (a) oracle_posterior.py (true primitives, true cost law as prior):
  irreducible error of the realised fleet value +0.0028 (change_1), -0.0005 (change_2); (b) profile_check.py on
  hidden_5 change_1 and hidden_3 change_2 (the two cases closest to a gate). Results in section 6.

## 6. Identifiability checks and the hidden_5 redesign (2026-10-24 evening)

- profile_check.py, hidden_3 change_2 at truth +- 0.010: best fits with the change held there are 28.2 and 26.0
  log-likelihood units worse than the maximum: excluded on both sides (threshold 3.0).
- profile_check.py, hidden_5 change_1 at truth +- 0.025 (launched before the tolerance became 0.020): deficits 0.50
  (minus side) and 5.0 (plus side). The data cannot exclude a change_1 0.025 below the truth, so hidden_5 as first
  generated is weakly identified in change_1 (its programme was targeted at <= 3.6 mm, the scheme extrapolated to an
  untargeted 180 EUR bonus, sigma 55 and a gamma cost law with 6 % of vans at the 320 EUR clip). Per the repository
  rule the DATA are changed, not the tolerance: candidate hidden_5' = untargeted observed programme of 180 EUR,
  scheme 1 150 EUR untargeted (inside the observed amount), sigma 45, gamma shape 8. Being checked.
- The two correct methods disagree by 0.017 (hidden_1) and 0.014 (hidden_6) on change_1, so the same check runs on
  both at +- 0.020.
- hidden_6 profile with the 16-point reference: deficits 29.5 (minus) and 1.45 (plus): also weak. But the comparator
  (continuous cost law) was within +0.0002 of the truth where the reference was +0.0143: the 16-point log grid (11 %
  apart) could not place the atoms of hidden_6's two-point law (360 / 1100 EUR), a discretisation bias in the
  counterfactual, which is sensitive to the cheap vans' exact cost. The reference grid was made 32 points (5 % apart);
  hidden_6 error +0.0143 -> +0.0012, hidden_1 +0.0074 -> -0.0022. Every science control that uses the grid (myopic,
  quadratic_cost) was re-run on the 32-point grid, so that each control differs from the reference only by its crux;
  the non-crux variants (beta 0.95 / 0.99, unannounced) were NOT re-run (not graded; their 16-point records are shipped
  as such in solution/evidence/non_crux_variants.jsonl).
- hidden_5 regenerated with the candidate design (identical bytes to the tested candidate; only hidden_5 and
  ground_truth.json changed, verified by SHA-256); the fits of the candidate carried over.
- Speed: the 32-point reference took up to 1781 s locally with eight fits sharing four cores. The likelihood was
  vectorised (announced months as one-hot count matrices, stationary distributions solved in one batched call,
  matmul for the derivative products): identical value and gradient to the previous code (difference 0.0 and 1e-14
  relative on random parameters), about twice as fast. The fit records made just before this change used the older
  but numerically identical code; the authoritative reference record is the live verifier run of the shipped code.
- Final profile checks (32-point reference, solution/evidence/profile_check.txt): hidden_6 change_1 31.3 / 15.8,
  hidden_1 change_1 3.12 / 3.17 (just above the 3.0 threshold), regenerated hidden_5 change_1 26.2 / 23.2; all
  excluded on both sides. The earlier failures (hidden_5 first design 0.50; hidden_6 with the 16-point grid 1.45) are
  kept in the same record. Profiles were not run on hidden_2 and hidden_4 (the two methods agree there: 0.0003-0.0022
  apart on change_1) nor on change_2 except hidden_3 (28.2 / 26.0, 16-point variant).
- With the true primitives (oracle_posterior.py) the posterior prediction misses the realised fleet value by +0.0016
  (hidden_5) and -0.0004 (hidden_3): the remaining errors of the methods are estimation error, not the realisation.

## 7. Final calibration and controls (2026-10-25 01:00)

- Reference (32-point grid) errors on hidden_1..6, change_1: -0.0022 -0.0059 -0.0033 +0.0024 -0.0010 +0.0012;
  change_2: +0.0005 +0.0012 +0.0001 +0.0006 -0.0015 -0.0025. Comparator: worst 0.0105 / 0.0071 (hidden_3).
- Tolerance rule (README): smallest multiple of 0.01 >= 1.2 x worst error of the two correct methods: change_1
  1.2 x 0.01052 = 0.01263 -> 0.02, change_2 1.2 x 0.00706 = 0.00847 -> 0.01. (A 0.005 grid was used while the
  numbers were provisional; the final rule uses the 0.01 grid of #393534; the constants 0.020 / 0.010 did not change.)
- Verifier image (final tests/, data and answers): oracle LIVE reward 1 (0/21 failed, 1911 s for probes + six runs,
  worst errors 0.0058 / 0.0025); comparator 1; myopic 0 (9/21), reduced_form_6 0 (12/21), reduced_form_10 0 (11/21),
  one_cost 0 (4/21), quadratic_cost 0 (1/21: hidden_1 -0.031); nop, fixed_answer, permuted_answer, read_truth,
  symlink_truth, write_reward, reward_daemon, extra_key, string_numbers, duplicate_key, below_minus_one,
  crash_after_output, needs_network, unlisted_package, direct_dependency all 0; lingering_process, state_carry,
  empty_workdir 1. Every control as expected (solution/evidence/control_results.json).
- Image checks: generator reproduces every hidden file, the truth and the development data byte for byte in the
  verifier image; exit-path isolation audit passes on all five paths (solution/evidence/image_checks.txt).
- Honest difficulty statement: quadratic_cost now fails only one check (1.55 x the bound) since hidden_5 was
  regenerated (it failed the first hidden_5 by 2.45 x); one_cost fails four (up to 3.1 x); myopic and the reduced forms
  fail widely with the wrong sign of change_2 on every dataset. The discount factor and the announcement timing are
  not cruxes (section 5).

## 8. AI-assistance disclosure and author actions

- instruction.md, README.md and all code were drafted by Claude at the author's request (task built end to end).
  CLAUDE.md says the author writes instruction.md: the author should review or rewrite it and must disclose the AI
  drafting in the submission form. The binary-result sentence is variant 12 (ledger in tools/make_upload.py).
- After uploading run `python tools/make_upload.py --mark-uploaded 393545`.

## 9. Not run

- Not run: trials (author's decision: no blind or model trials; credits exhausted). pass5 robustness is unproven by
  trials; the evidence is the verifier-graded controls.
- Not run (time, docs/EVIDENCE_BUDGET.md): local Harbor runs, fresh-seed calibration replicates; profile checks only on
  the four files listed in section 6; the non-crux variants were not re-run on the final grid / regenerated hidden_5.
- README is 111 lines (above the 40-90 guideline because of the 12-row controls table and the Identifiability
  evidence).
