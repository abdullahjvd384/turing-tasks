# Task 392708 — PROJECT_LOG (new task, 2026-11-02)

The previous task under this ID (storage-selected-cascades) was refused by the platform's Run Checks as a re-skin of
#393534 and deleted (commit 8be90a1). This is a new task. Brief (author, 2026-11-02): study #381730, keep its
mathematical domain, build a substantially different concept with adversarial traps; no model evaluations.
Constraints: `tools/similarity.py 392708` at most 50 % against every task; physical premise table; no trials; heavy
CPU work only after the author frees the machine.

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
