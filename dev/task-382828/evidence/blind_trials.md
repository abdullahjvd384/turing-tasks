# Blind trials (task #382828)

Each trial gave a Claude Opus 5.5 agent only a brief with the facts of the instruction (with
provisional tolerances), the three development surveys and a Python environment equal to the
task image's packages. The agents worked in a sandbox outside the repository and never saw the
hidden surveys, the generator or the reference. Their programs were then graded on the hidden
surveys. All grades are in `blind_trial_grades.json`.

## v1 data (single-population scatter with width-dependent spread; superseded)

| Trial | Effort, time | Approach | Hidden result (zero-point / slope errors) |
|---|---|---|---|
| quick_v1 | low, 21 min | selection likelihood with the r² distance prior; measured width treated as exact; no validation | **reward 0**: slope +0.26 … +0.46 on all six |
| careful_v1 | high, 3 h 45 min | full selection + errors-in-variables likelihood, spline width function, flexible scatter of fixed shape; 9 simulated scenarios | reward 1: ≤ 0.010 / ≤ 0.044 |

The careful pass led to v2: a hidden two-population scatter whose shape changes with line width.

## v2 data (the uploaded version)

| Trial | Effort, time | Approach | Hidden result |
|---|---|---|---|
| quick_v2 | low, 33 min | normal width function, normal scatter with log-linear spread; no validation | **reward 0**: slope +0.18 … +0.64 on all six; 4 of 6 runs over 600 s |
| careful_v1 program, re-run on v2 | — | the v1 careful agent's final program | **reward 0**: zero-point −0.027 on hidden_1 |
| careful_v2 | high, 3 h 10 min | found that the skewness of the scatter changes sign with η; staged mixture whose weights, means and widths vary with η; 3-Gaussian width function; validated on its own simulations | reward 1: zero-point −0.023 … +0.007, slope +0.013 … +0.140 |

**Reading.** Agents that adopt a default, or that do not test the shape of the scatter, fail:
the low-effort runs and a full fixed-shape likelihood. An agent that runs the long diagnostic
(residual-shape checks under truncation and errors in variables) can find the structure and
pass.
