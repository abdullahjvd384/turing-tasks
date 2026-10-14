# Blind agent trials

**Protocol.** Each trial ran in a sandbox outside the author's repository holding only the task
brief (the facts the instruction states, with the tolerance), the three development literatures,
an empty `estimator/` directory and an isolated Python environment with exactly the grading
packages. The agent was told the path mapping, to work only in the sandbox, and not to use the
network. Its program was graded with the real verifier image on the hidden literatures (2 CPUs,
4 GB, no network, 600 s per run). Agents: Claude Opus 5.5 subagents, effort low ("quick": "work
efficiently") or effort high ("careful": "take the time you need; validate thoroughly"). No GPT
model is available locally.

## Design 2: standard errors log-uniform in every literature (abandoned)

| Trial | Agent | Approach | Reward |
|---|---|---|---|
| quick_v1 | Opus low, 58 min | G on a grid, p a step function with a total-variation penalty and merged cells; **inferred from the three development files that the standard errors of all studies follow a 1/s law and added the likelihood of the standard errors** | 0 by 0.001 |

Errors on hidden 1 to 6: -0.021, +0.015, +0.009, -0.014, +0.046, +0.013 (tolerance 0.045). The
task was too easy: the law of the standard errors was a regular structure that the stated facts
did not need, and knowing it identifies the publication function from the counts of published
studies per standard error. On data where every literature has its own law, the same program is
off by +0.16 to +0.20 on two sets and fails four or five of six in each of three replicates,
while the reference stays within 0.035.

## Design 3b: per-literature standard-error laws (current), brief_v2 with tolerance 0.040

| Trial | Agent | Approach | Errors hidden_1 … hidden_6 | Reward |
|---|---|---|---|---|
| quick_v2 (interim, office PC) | Opus low | G grid, p cells, slow (313–353 s) | +0.211, +0.037, −0.076, +0.046, +0.016, −0.116 | 0 |
| careful_v2 (interim, office PC) | Opus high | G grid, step p by binary segmentation | +0.001, +0.137, +0.019, +0.046, +0.055, −0.001 | 0 |
| quick_v3 | Opus low, 15 min | G on 70 points, p on 0.25 cells; saw +0.068 in its own check and stopped | +0.060, +0.089, −0.004, −0.035, −0.009, −0.061 | 0 (raw) |
| careful_v3 | Opus high, 8.9 h | plateaus + step/probit/logistic/linear transitions, log-spline G, LR ≥ 20 forward selection, floor prior | +0.002, +0.000, +0.000, −0.013, +0.000, −0.001 | **1** |

The careful agent passes design 3b: the task must be hardened (PROJECT_LOG §11).
