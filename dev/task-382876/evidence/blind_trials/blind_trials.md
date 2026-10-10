# Blind agent trials — #382876 v1 (2026-10-11)

Protocol: sandbox `C:/Users/abdul/inc_trials/<trial>` outside the repository with the brief
(facts list, `brief_v1b.md`), the three development line lists, an empty `estimator/` and an
isolated venv with exactly the grading packages; the agent is told the path mapping and to work
only there. Graded with the real verifier image (`grade_trial.sh`: 2 CPUs, 4 GB, no network) on
the hidden sets of v1a (the sizes and tolerances its brief stated, 0.30 / 1.20) and v1b (the
current data, official `test.sh`, tolerances 0.25 / 1.00).

| Trial | Model / effort / brief | Approach | v1b reward | Worst error median / q95 (v1b) |
|---|---|---|---|---|
| quick_v1 | Opus 5.5, low, **old brief** ("recording independent of incubation"; cut at onset not stated) | joint curve + log-spline density, but per-window conditional likelihood; then windows ≤ 2 days only | **0** (7/19 failed) | −1.54 / −1.13 |
| careful_v1 | Opus 5.5, high, old brief + erratum (cut at onset) mid-run; 1 h 58 min, 88 tool calls | joint penalised likelihood, log-spline curve and log-spline density on (0, 21], AIC-weighted penalties, ~300 own simulations | **1** (19/19) | +0.18 / +0.35 |
| quick_v2 | Opus 5.5, low, **corrected brief**, final tolerances; 9 min, 10 tool calls | nonparametric EM on a 0.25-day grid for curve and density, "ghost" cases for truncation, [1,2,1] smoothing; one simulation check | **1** (19/19) | +0.19 / +0.70 |

**Reading.** Under the stated facts (coarsening at random, constant ascertainment, truncation at
onset ≤ T, independent incubation) the joint likelihood with a flexible curve and a flexible
density is exactly correct whatever the hidden forms are. That is the current best practice
(Reich et al. 2009 extended; Charniga et al. 2024), and a low-effort frontier agent writes it in
minutes. v1 therefore fails the pass5 gate and needs a scientific redesign.
