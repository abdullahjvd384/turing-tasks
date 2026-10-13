# Blind trial careful_v5b (Claude Opus 5.5, effort high), 2026-10-12 20:16 – 2026-10-13 00:19 (4 h 04 min)

Laptop, fresh sandbox `C:/Users/abdul/tf_trials/careful7` with the v5b development surveys and the
brief `brief.md` (instruction text, tolerances 0.03 / 0.13 / 0.15). Python venv with the task's
packages. The agent saw nothing else.

## What the agent built (its own report, shortened)

- Penalised maximum likelihood of the full selection model: true distance integrated with the r²
  prior (Gauss–Hermite, 5 nodes, for cz < 3500; a moment-matched normal in μ above), the selection
  normaliser over the whole survey volume (cz window × magnitude limit × `mag_err`), line-width
  errors deconvolved on 0.015-dex bins.
- Line-width function: free log-density, 30 B-splines with a second-difference penalty.
- **Scatter: a three-component normal mixture at every η; weights, means and log-widths are cubic
  B-splines in η with 20 basis functions over the data range of `logw` (knots ≈ 0.07 dex apart),
  light second-difference penalties; the mixture mean is subtracted at every η.** Soft bounds:
  component offsets ±2 mag, widths 0.03–1.2 mag.
- Two stages (one normal scatter, then the full model), L-BFGS-B with analytic numba gradients,
  wall-clock guard at 470 s.
- Validation: 47 simulated surveys graded against known truth (12 from its own dev fits; 35 with
  structured scatter laws including steps at 2.40/2.45/2.60/2.65, a narrow width bump, sign-flipping
  and saw-tooth skewness, heavy tails, a faint tail rising at low η); all passed. Weakest case:
  slope −0.10 … −0.14 for a strong faint tail at low η. Doubling the η resolution (40 basis
  functions) or four components changed the dev answers by ≤ 0.001 / 0.01 / 0.05.
- Development surveys: 113–152 s per run on a quiet machine.

## Result on the v5b hidden surveys

`grade_hidden_v5b.json`: **reward 1** at 0.03 / 0.13 / 0.15.

| Survey | Δ zero-point | Δ slope | Worst quantile error | Time |
|---|---|---|---|---|
| hidden_1 | +0.005 | −0.015 | 0.068 | 164 s |
| hidden_2 | +0.001 | +0.047 | 0.052 | 112 s |
| hidden_3 | −0.003 | −0.032 | 0.030 | 123 s |
| hidden_4 | −0.009 | +0.074 | 0.123 | 138 s |
| hidden_5 | −0.016 | +0.023 | 0.022 | 165 s |
| hidden_6 | −0.005 | +0.004 | 0.058 | 156 s |

## Reading

The agent chose a scatter model whose shape can change locally along η at about the resolution of
the reference (0.05-dex knots), so the 0.10–0.12-dex bands of v5b are resolved; the weak structure
of the development surveys did not mislead it because it chose the resolution a priori. v5b is
therefore not shipped (standing instruction: both trials must fail).
