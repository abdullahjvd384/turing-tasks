# Design brief — rough-volatility-inference (TB-Science #381774)

> Working notes for the author. Not part of the upload. instruction.md is written by the author
> from `instruction-facts-checklist.md`.

## 1. One-line summary

Estimate the Hurst exponent H of log-volatility from fifteen years of noisy one-minute prices. The
deliverable is an estimator graded on six hidden datasets whose true H ranges from very rough
(0.05) to classical smooth volatility (0.5).

- Folder `tasks/task-381774/`, `name = "terminal-bench-science/rough-volatility-inference"`
- mathematical-sciences / statistics / stochastic processes · 2 CPU / 4 GB · agent timeout 18000

## 2. The science and why it is a live question

Gatheral, Jaisson & Rosenbaum (2018, "Volatility is rough") regressed the log of the
log-variogram of daily realized variance on log lag and found H ≈ 0.1 across assets. Rough
volatility models followed. Cont & Das (2022, "Rough volatility: fact or artefact?") and
Fukasawa, Takabatake & Westphal (2022, "Consistent estimation for fractional stochastic
volatility model under high-frequency asymptotics") showed that the regression is biased. Daily
realized variance is only a *proxy*: it carries measurement error, and it is an integral over the
day rather than spot variance. The question of how rough volatility really is remains open.

## 3. Traps (each verified by prototype / calibration)

| # | Naive move | Effect | Expert move |
|---|---|---|---|
| T1 | regress log-variogram of log RV on log lag (GJR 2018) | measurement error flattens the short-lag variogram → H too low; integration steepens it → H too high; the net bias depends on H (+0.09 at H = 0.05, ≈0 at H = 0.25, −0.17 at H = 0.5) | model the proxy: spectrum of the *integrated* fOU plus a white measurement-error term (Whittle) |
| T2 | fix the proxy (noise/jump robust) but keep the regression | measurement error is smaller, so the integration bias dominates → H too high on rough data (+0.12 to +0.15) | as T1 |
| T3 | add a noise term but model point-sampled volatility | ignores integration → H too high (+0.13 to +0.22) on rough and intermediate data | integrate over the day |
| T4 | model integration but no noise term | H too low on smooth data (−0.11 to −0.20) | add the measurement-error term |
| T5 | one-minute RV as is | microstructure noise and jumps contaminate the proxy | noise correction / realized kernel, jump truncation |

Key property: being "more flexible" does not help. The bias comes from what is observed, not from
the model family. The fix is a specific modelling insight: the proxy is an integral measured with
error.

## 4. Grading

`{"hurst": H_hat}` per hidden dataset; pass iff `|H_hat − H| ≤ TOL_H` on all six. The tolerance
comes from Monte Carlo calibration (≥ 40 replicates per hidden set; reference and two positive
variants must pass all six in ≥ 99% of replicates).

## 5. Open decisions (author)

1. Tolerance value: set after calibration (candidate 0.07–0.08).
2. Publish the tolerance in instruction.md or withhold it (recommended: withhold).
3. Whether to also grade η (vol of vol). Currently not graded: η is poorly identified at
   H → 0.
