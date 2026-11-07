# Task 392708 — PROJECT_LOG (new task, 2026-11-02)

The previous task under this ID (storage-selected-cascades) was refused by the platform's Run Checks as a re-skin of
#393534 and deleted (commit 8be90a1). This is a new task. Brief (author, 2026-11-02): study #381730, keep its
mathematical domain, build a substantially different concept with adversarial traps; no model evaluations.
Constraints: physical premise table; no trials; heavy CPU work only after the author frees the machine.

## 1. What #381730 is (inspected: instruction, README, solution/estimate.py, tests/generate_data.py, test_state.py,
## environment/Dockerfile, data, ground_truth.json)

- Domain mathematical-sciences / statistics, subcategory point processes. Data: event times of 3 instruments in 20
  sessions, plus outage intervals. Model stated: linear 3-type Hawkes, truncated power-law kernel (c in [1, 10] s,
  gamma in [0.4, 0.9]). Scored: branching matrix (0.10), spectral radius (0.07), realised endogenous fractions (0.10).
- Background = time-of-day shape x random exogenous activity level. The FORM of the level is hidden (data: Markov
  regime jumps, dwell 7-20 min, lognormal levels); only corr(level(t), level(t+u)) >= 1 - u/420 is stated.
- Reference: EM with parent labels latent and the level path integrated out by forward-backward on a 30-s grid.
- Underlying patterns that make it hard:
  P1. exogenous latent heterogeneity and endogenous dependence produce the same symptom (clustering); only a
      restriction on the latent process separates them;
  P2. latent form hidden, quantitatively restricted; the textbook defaults (independent blocks, fixed effects per
      block) are biased in opposite directions (incidental parameters);
  P3. partial observation where unobserved units still act (outages);
  P4. one score is a realised latent functional (endogenous share) known exactly from the generator.

## 2. Design (proposed to the author, awaiting approval)

Same domain (statistics, point processes), different concept: a SPATIAL point pattern with INHIBITION (competition)
instead of a temporal pattern with excitation. Working title `turing/canopy-competition-inference`.

- Story: mapped trees in forest plots. Trees compete (a tree suppresses recruits within a few metres: hard core +
  soft inhibition) while habitat (soil, canopy gaps) varies in patches with sharp edges, which aggregates trees.
- Model stated: pairwise-interaction Gibbs process, Papangelou intensity beta * H(u) * prod_k phi(|u - x_k|), with a
  stated interaction family (hard core h, soft repulsion of strength gamma up to range R, ranges given). Habitat H:
  form hidden (data: a patch mosaic, sharp edges), restricted by corr(H(u), H(v)) >= 1 - |u - v| / l, E H = 1.
- Two kinds of holes in the survey: unsurveyed patches (trees exist and compete, not recorded) and rock / water
  (no trees). Treating one as the other biases the answer.
- Scored: interaction strength and range, and a realised latent functional: the share of habitat capacity removed
  by competition, 1 - N / integral(beta H) over the surveyed area (known exactly from the generator).
- Traps: (a) aggregation by habitat masks inhibition (homogeneous fit: inhibition far too weak); (b) smooth trends /
  kernel intensity estimates cannot follow sharp patch edges (residual aggregation) and fine ones absorb the
  inhibition (incidental parameters): a bias-variance squeeze the agent's own simulations do not reveal if it
  simulates its own smooth habitat; (c) hole types; (d) edge correction at the plot boundary.
- Exact simulation of the truth by dominated coupling from the past (Kendall & Moller 2000); truth independent of
  the oracle.
- Kill-fast probes before building (need CPU): (1) identifiability: a correct latent-mosaic fit recovers gamma, R
  and the share on 3 realisations; (2) the strong generic baseline (logistic pseudo-likelihood with a penalised
  spline trend, two smoothness levels) and a kernel-reweighted pair-correlation fit fail by a wide margin;
  (3) runtime of the reference within 600 s on 2 CPUs. If (2) fails to separate, kill and fall back.
- Fallback concept (same domain): superposition of unlabelled renewal streams (deconvolution of the interval law
  from the pooled stream's second-order structure; ill-conditioned inversion as the numerical trap).

## 3. Kill-fast probes of the tree-competition design (2026-11-02): KILLED

Probe code: `dev/task-392708/probe/` (gen.py birth-death MH generator, ref.py penalised pseudo-likelihood with a GMRF
habitat and 20-m block-CV smoothness, est.py / run*.py controls). 8 realisations per probe, 480 x 300 m plots,
2,000-3,500 recorded trees.

- Soft-core (1 - (r/R)^2)^2 kernel: R weakly identified (reference R errors up to -1.25 m, share errors up to -0.14).
  Strauss hard-core: R exact for every method (not a discriminating score).
- GMRF smoothness: the Laplace marginal pseudo-likelihood picks kappa far too small (theta -> -4, share -> 1): pseudo-
  likelihood curvature is not a likelihood. 20-m block CV picks the right smoothness (theta within 0.10, share within
  0.025 on cell areas >= 1500 m^2, log-sd <= 0.7).
- Strong generic baselines: Strauss pseudo-likelihood with a log-KDE habitat offset is biased + for wide and - for
  narrow bandwidths, crossing zero near 6 m (theta <= 0.08, share <= 0.04 off); with a free slope on the log-KDE
  offset (b about 3: competition compresses the visible density contrast) at 15 m it matches the reference on theta,
  share AND the habitat log-variance (errors 0.06 / 0.09 / 0.14 vs reference 0.10 / 0.08 / 0.19).
- Partial census (45 % of 20-m quadrats unsurveyed): border correction leaves theta errors up to 0.36 even with the
  true habitat; no border correction biases the share by -0.04 to -0.12, but log-KDE without border correction lands
  within 0.07 (two mistakes cancel).
- Verdict: every generic smoothing family has a bias that changes sign with its bandwidth, so a tuned member passes;
  the reference has no structural advantage. Killed by the kill-fast rule (probe 2). Do not rebuild this family
  (spatial Gibbs inhibition + latent habitat field, scored on interaction / competition share / habitat variance).

## 4. Merged machine logs: probes (author chose this concept, 2026-11-07)

Probe code: `dev/task-392708/probe2/`. Model: K identical compressors; start -> fixed anti-short-cycle timer tau (wall
clock) -> Gamma(a, scale) excess in operational time of a shared exogenous load (regime jumps x time-of-day shape). The
meter logs one unlabelled stream: each start detected with probability det, plus spurious starts of other equipment at
rate nu.

- Without meter errors the largest count in a window of length tau equals K on every test log: a trivial answer.
  With det 0.82-0.92 and a 6-28 % spurious share it reads 7, 8, 10, 12 for K = 4, 6, 8, 10.
- Pair deficit below tau, normalised by a kernel rate of any width: K too high at every width (6.4, 11.4, 19, 30).
  Rate x first peak lag: K too low (2.8, 3.8, 6.2, 7.5). One-directional, unlike the tree design.
- Filter debugging: likelihood first favoured the wrong settings. Particle count was NOT the cause (converged from 400
  to 6400 particles). The cause was a filter bug: an unrecorded start was charged survival for the whole step. After the
  exact competing-risks draw the true setting wins with a coarse grid and true a, tau.
- Strong generic control, full second-order fit of the pair-lag histogram (timer, gamma renewal, load correlation, meter
  errors) with free nuisance parameters: picks K correctly on 9 of 20 logs (K 3-7); the fit error is nearly flat in K.
- Open: reference with all nuisance parameters estimated (p6.py, 12 logs).

### 4.1 Physical-premise review of the first story (subagent, 2026-11-07) and corrected specification

A staged rack failed: compressors in a rack are staged on suction pressure, so they are not independent, and the shared
regime could not be door openings or defrost (those are per room). Corrections: K chill rooms, each with its own single-
compressor condensing unit, thermostat and suction line; shared load from store-wide dock activity, shift pattern and
ambient; duty below 50 %, start rate proportional to x(1 - x) at duty x (the generator applies this map); start-to-start
timer 240-360 s; excess mean 450-900 s; regime log-sd 0.15-0.30; spurious sources fans and pumps (defrost dropped);
compressor stops not logged. 90 days of data.

### 4.2 Reference on the corrected specification (p10.py, 16 fresh logs, candidates K = 2-9)

SAEM with path sufficient statistics of the particle filter, timer on a grid. K correct on 15 of 16 logs (K 3-5: 12 of
12, smallest log-likelihood gap 13; K = 6: 3 of 4). Strong second-order fit: 9 of 16 (K 5-6: 2 of 8). Timer and shape
trade off along a ridge, and so do detection and cycle; spurious share and mean cycle are recovered well.
Candidate scores: K exact, spurious share, mean cycle.

### 4.3 Six-machine miss diagnosed; PAUSED by the author (2026-11-07), resume from here

p11.py on log #11 (K = 6): best K = 6 fit -282565.6, best K = 7 fit -282574.2, truth -282574.2. Right count wins by 8.6,
thin. Different starts differ by up to 75, so the search needs several starts. On log #5 a fit with timer 301 beats the
truth (timer 256) by 21: the timer is not pinned down, do not score it.

Nothing built yet in `tasks/task-392708/`. Next, in order:
1. `tests/generate_data.py` (fresh): 3 dev + 6 hidden specs, pre-registered seeds, K mostly <= 5 (planned hidden K 4, 4, 5, 5,
   5, 6), duty 0.10-0.15, truth = K, realised spurious share, realised mean cycle (T K / all true starts). Files
   `starts.csv`, `log_info.csv`; hidden copies `hidden_<name>` (template hands them over under the documented names).
2. `solution/estimate.py` (fresh, 2 processes, under 600 s): screen K 2-8 on a quarter of the log; refine the top 3 with 2
   starts on half the log; full-log likelihood at about 600 particles, 2 seeds; final SAEM on the winner. Clip timer to
   [200, 400], shape to [2, 10]. Current probe code is too slow (8-18 min on one CPU).
3. Validate each spec on fresh replicates, calibrate tolerances (heavy CPU), then verifier from
   `dev/shared/verifier_template/` (one `_DatasetChecks` subclass per dataset, no parametrize), instruction (Claude drafts,
   disclose every sentence), README with the Physical premise table from section 4.1, controls, structurally independent
   comparator (try synthetic likelihood on higher-order window statistics), Docker validation.
