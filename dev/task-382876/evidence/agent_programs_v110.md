# Saved blind-trial programs re-graded on version 1.1.0 (2026-10-22)

Each program is the estimator a Claude Opus 5.5 agent wrote in an earlier blind trial (briefs before version
1.1.0). Graded unchanged by the real verifier image of version 1.1.0 (`tests/test.sh`, 22 tests, 2 CPUs,
4096 MB, no network), on the six hidden line lists.

| Program | Agent | Reward | Errors outside the tolerances (0.20 median / 0.45 q95, days) |
|---|---|---|---|
| v4quick | low effort, 44 min; solved an earlier stated variant (6 + 6 free position factors, more short visits, tolerances 0.25 / 0.55) | 0 | hidden_2 median +0.415, hidden_4 median +0.254, hidden_6 median -0.325 |
| careful_v4 | high effort, ~4.5 h; diagnosed arrival-day and departure-day effects | 0 | hidden_6 median -0.397 |
| careful_v3 | high effort, 6.9 h; smooth additive position profile | 0 | hidden_2 median +0.418, hidden_4 median +0.312, hidden_6 median -0.263 |
| quick_v5 | low effort; smooth profile, parametric families | 0 | hidden_1 q95 0.776, hidden_2 median 0.360, no valid output on hidden_6 |
