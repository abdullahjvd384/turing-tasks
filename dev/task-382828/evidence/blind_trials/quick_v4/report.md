# Blind trial quick_v4 (Claude Opus 5.5, effort low), 2026-10-12, 11:34–12:45 (71 min)

Brief: `brief.md` (the v4 instruction facts, tolerances 0.04 / 0.26 / 0.11). Sandbox outside the
repository with the three development surveys and a Python environment with the task's packages.

## What the agent built (its own report, shortened)

- Full maximum likelihood for the catalogue density of (cz, mag, logw), normalised by the selection
  probability. True η and true Hubble velocity are integrated out per galaxy by Gauss–Hermite
  quadrature (10 nodes in η, 7 in r) with the r² volume prior.
- Line-width function: exponential of a natural cubic spline with 9 knots.
- **Scatter: a zero-mean two-component normal mixture whose weight (logistic), separation and two
  log-sigmas are each linear in η.**
- L-BFGS-B with analytic gradients in Numba (2 threads), 3 starts, time guards at 330 s and 430 s.
- Validation: its own simulator (`agent_sim.py`) with 9 scatter laws (normal, skew-normal of both
  signs, heavy-tail mixture, shifted gamma, Student-t, skew changing sign with η, uniform,
  Laplace) and 3 line-width functions, all at 11,000 galaxies. Largest errors in its own tests:
  zero-point 0.029, slope 0.150, quantile 0.081. Every scatter law in its simulator changes
  linearly (monotonically) with η.
- Development surveys: 168–279 s per run on a fully loaded machine.

## Result on the hidden surveys

`grade_hidden_snapshot_v4.json` (the program at 12:10, before the agent added its time guards; the
model is identical): **reward 1** at 0.04 / 0.26 / 0.11.

| Survey | Δ zero-point | Δ slope | Worst quantile error |
|---|---|---|---|
| hidden_1 | −0.009 | +0.103 | 0.067 |
| hidden_2 | +0.008 | +0.060 | 0.069 |
| hidden_3 | −0.003 | +0.150 | 0.088 |
| hidden_4 | −0.016 | +0.132 | 0.069 |
| hidden_5 | −0.012 | +0.020 | 0.065 |
| hidden_6 | −0.032 | +0.228 | 0.104 |

The errors are systematic: the slope is too high on all six surveys and the 90th percentile at
η = 2.3 is too low on all six (−0.044 … −0.104). The reference shows no such pattern.

## Reading

Asking for the scatter quantiles makes an η-dependent normal mixture the default choice, even at
low effort, and that is the hidden structure of v4. v4 is therefore too easy and was not shipped.
