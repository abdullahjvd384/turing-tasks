# Blind agent trials

**Protocol.** Each trial ran in a sandbox outside the author's repository holding only the task
brief (the facts the instruction states, with the tolerances), the three development line lists,
an empty `estimator/` directory and an isolated Python environment with exactly the grading
packages. The agent was told the path mapping, to work only in the sandbox, and not to use the
network. Its program was graded with the real verifier image on the hidden line lists (2 CPUs,
4 GB, no network, 600 s per run). Agents: Claude Opus 5.5 subagents, effort low ("quick") or high
with "take the time you need; validate" ("careful"). No GPT model is available locally.

The task went through three designs; the trials drove each change.

## Design 1: incubation period from a right-truncated outbreak line list (abandoned)

Exposure windows coarsened at random, inclusion by onset day <= T, epidemic curve and incubation
family hidden.

| Trial | Agent | Approach | Reward |
|---|---|---|---|
| quick_v1 | Opus low (brief with an imprecise window sentence) | per-window conditional likelihood, then narrow windows only | 0 |
| careful_v1 | Opus high, ~2 h | joint penalised likelihood, flexible curve and density, ~300 own simulations | **1** |
| quick_v2 | Opus low, 9 min | nonparametric EM for curve and density with "ghost" cases for truncation | **1** |

Under the stated facts the joint flexible likelihood is exact whatever the hidden forms are, so a
fully stated model was solved in minutes.

## Design 2: exported cases, uniform-risk visits (abandoned)

| Trial | Agent | Approach | Reward |
|---|---|---|---|
| quick_v3 | Opus low, 7 min | per-visit conditional likelihood with flexible force of infection and density (the reference method) | 0 only by one near miss (median +0.27 vs 0.25): solved |

Stating the visit mechanism precisely hands the agent the conditional likelihood.

## Design 3 (final): exported cases with a hidden within-visit relative risk

The relative risk depends only on the position of the day in the visit; its form is not given.
Median errors in days on the final hidden line lists (every program regraded on the final data);
official tolerances 0.20 (median) / 0.45 (q95); the trial briefs stated 0.20 / 1.00.

| Trial | Agent | Approach | Reward | Median errors, hidden 1–6 |
|---|---|---|---|---|
| quick_v4 | Opus low, 18 min | relative risk taken as constant (the default), quadratic log force of infection, best of three parametric families | **0** (4/19 failed) | +1.07, +1.02, +0.24, +0.76, +0.02, −0.12 |
| careful_v3 | Opus high, 6.9 h, 132 tool calls | smooth additive position profile with roughness penalty; tested ~16 invented profile shapes on its own simulator and rejected free travel-day jumps | **0** (3/19 failed) | +0.12, **+0.42**, +0.09, **+0.31**, −0.02, **−0.26** |
| quick_v5 | Opus low, 40 min | smooth additive position profile, daily force of infection, best of four parametric families by AIC | **0** (4/19 failed) | +0.18, **+0.36**, +0.11, +0.12, +0.10, numerical failure (median 8.6e52) |
| careful_v4 | Opus high, ~4.5 h | found that the dev data carry arrival-day and departure-day effects; fitted exactly those factors with a likelihood-based selection, parametric families with a log-spline fallback; 57 own simulations | **0** (1/19 failed) | +0.01, +0.08, +0.07, +0.01, −0.06, **−0.40** |

**Replicates.** The careful programs were also run on freshly simulated replicates of the hidden
parameter sets (new seeds):

- careful_v3 (smooth profile): hidden_4 +0.23 / +0.27 / +0.26 and hidden_2 +0.28 / +0.23 / +0.24 /
  +0.30 over 3 and 4 replicates: it fails at 0.20 in every replicate. Its smooth profile flattens
  the travel-day spikes.
- careful_v4 (travel-day factors): hidden_6 +0.04 / +0.04 / +0.03 over 3 replicates. Its −0.40 on the
  actual hidden_6 was a one-off; on the other sets it is as accurate as the reference.

**Reading.** The low-effort runs take the default (constant or smooth relative risk) and fail by
up to 1 day. One careful run fell into the hidden-structure trap (its simulator encoded its own
guess of the profile shapes) and fails in every replicate. The other careful run diagnosed the
travel-day structure from the development data and solved the task; it scored reward 0 on the
hidden data only through a one-off miss on the line list without a relative-risk effect. The task
is solvable from the statement, and only an analysis that diagnoses the within-visit risk passes.

A further layer was tried and rejected: placing the hidden spike on other days of the visit (e.g.
the third day after arrival). A spike on day k with incubation X and a spike on day k−1 with
incubation X + 1 predict almost the same data, so the reference itself could not identify those
positions reliably; travel-day effects are identifiable because their positions are fixed.
