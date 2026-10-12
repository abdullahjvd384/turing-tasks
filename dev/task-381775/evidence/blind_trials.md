# Blind agent trials

**Protocol.** Each trial ran in a sandbox outside the author's repository holding only the task
brief (the facts the instruction states, with the tolerances and the sample-size ranges), the three
development sites, an empty `estimator/` directory and an isolated Python 3.11 environment with
exactly the grading packages. The agent was told to work only in the sandbox and not to use the
network. Its program was then graded on the hidden sites under the grading limits (600 s per run).
Agents: Claude Opus 5.5 subagents, low effort ("quick") or high effort with "take the time you
need; validate by your own simulations" ("careful"). No GPT model is available locally.

The task went through three versions; the trials drove each change.

## Version 1: smooth field, about 400 samples, one target (`site_mean`)

Correlation range 0.8–1.4 km.

| Trial | Agent | Approach | Result |
|---|---|---|---|
| quick_v1 | Opus low, ~20 min | joint model on a 24 × 24 dense grid, posterior mode, no sub-cell correction | **failed** (hidden_5 +0.28; high on every site) |
| careful_v1 | Opus high, ~3 h | sparse SPDE field on a fine grid, Laplace approximation with a skewness correction checked against HMC, averaging over hyperparameters, its own grid-bias correction | **passed** (errors −0.07 to +0.08) |

## Version 2: smooth field, about 1,000 samples, two targets

`exceed_frac` added; tolerances 0.125 / 0.035.

| Trial | Agent | Approach | Result |
|---|---|---|---|
| quick_v2 | Opus low | joint model on a 30 × 30 dense grid, posterior mode, normal-probability exceedance | **passed** (worst 0.76 × tolerance) |
| careful_v2 | Opus high | fine dense grid, sub-cell correction, HMC | **passed** (worst 0.83 × tolerance) |

With a smooth field a coarse dense grid is accurate enough, so the task was too easy.

## Version 3 (final design): rough field, 1,200–1,900 samples, two targets

Correlation range 0.35–0.6 km on the 10 km site. The programs of the earlier trials, run unchanged
on rough sites: quick_v1 +0.27 to +0.34 and quick_v2 +0.22 to +0.28 on `site_mean` (coarse dense
grids); careful_v2 +0.17 on hidden_1 after 529 s (its dense fine grid no longer fits the time limit).

Trials on the version-3 brief (tolerances 0.125 / 0.035), graded on the current hidden sites:

| Trial | Agent | Approach | Reward | site_mean errors, hidden 1–6 | exceed_frac errors, hidden 1–6 |
|---|---|---|---|---|---|
| quick_v3 | Opus low, ~15 min | sparse GMRF joint model on a 0.2 km grid, posterior mode, no sub-grid correction, normal-probability exceedance | **0** (2 of 12 checks failed, worst 1.50 × tolerance) | +0.107, +0.093, −0.002, +0.020, +0.120, +0.023 | +0.024, **+0.052**, +0.014, +0.017, **+0.042**, +0.018 |
| quick_v4 | Opus low, 77 min, 32 tool calls | joint Laplace model on dense grids (32 × 32 and 40 × 40 for the hyperparameters, 56 × 56 for the map), posterior mode, normal-probability exceedance | **0** (6 of 12 checks failed, worst 2.07 × tolerance) | **+0.142**, **+0.167**, +0.037, +0.066, **+0.191**, +0.082 | +0.017, **+0.072**, +0.008, +0.007, **+0.035**, +0.011 |
| careful_v4 | Opus max effort, 3.9 h, 116 tool calls | sparse SPDE joint model in three stages (0.2 km, 0.1 km, 0.05 km lattices), Laplace marginal likelihood for the hyperparameters, posterior means of both targets from Hamiltonian sampling; 67 own simulations, none outside the tolerances | **1** (0 of 12 failed, worst 0.36 × tolerance) | +0.010, −0.017, −0.042, −0.026, −0.034, −0.045 | −0.002, +0.004, −0.000, −0.005, +0.001, −0.005 |

quick_v3 and careful_v4 were graded locally under the 600 s limit (careful_v4: 66–112 s per site).

**Outcome.** The careful agent solves version 3 with a wide margin and is more accurate on
`exceed_frac` than the reference (worst 0.005 against 0.018). It also inferred from the development
sites that the simulated field is constant on 0.05 km cells aligned with the site (its last stage
uses that grid), which the brief does not state. Version 3 does not meet the requirement that a
careful agent fails; the task needs harder science before upload.
