# Blind trial quick_v5b (Claude Opus 5.5, effort low), 2026-10-12 20:16–20:49 (33 min)

Laptop, fresh sandbox `C:/Users/abdul/tf_trials/quick7` with the v5b development surveys and the
brief `brief.md` (instruction text, tolerances 0.03 / 0.13 / 0.15).

## What the agent built (its own report, shortened)

- Likelihood of (mag, logw) conditional on cz and selection; the selection probability on a grid
  of 60 cz values with the survey's mean `mag_err`.
- Line-width function: a mixture of three normals. True η integrated on 21 nodes.
- **Scatter: zero-mean two-component normal mixture whose weight, one offset and both log-widths
  are linear in η.**
- Peculiar velocities approximated as an extra magnitude variance (5/ln10 · σ_v/cz)².
- 19 parameters, L-BFGS-B with numerical gradients, stopped by a 420-s guard (almost certainly
  before convergence). No validation on simulations.

## Result

Not graded on the v5b hidden surveys: the run was stopped when the careful trial passed and v5b
was abandoned (its 420-s guard makes the result depend on machine load, so it was not graded while
other jobs ran). Its model is the `mix_linear` family, which fails every v5b hidden survey in
calibration. It is re-graded as a control on the final design.
