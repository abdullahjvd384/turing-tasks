# Contested conventions: enumeration and resolution

These are the points where competent practitioners could reasonably choose differently. Each
one that would change the verdict **must be stated in instruction.md**; the right-hand column
says what to state. (Data Quality §11 and §12.)

| # | Convention | Alternatives | Changes verdict? | Resolution to state in instruction.md |
|---|---|---|---|---|
| 1 | Branching matrix orientation | row = child/target vs row = parent/source | **yes** (transposed matrix fails) | `branching_matrix[i][j]` = expected number of instrument-*i* events directly triggered by one instrument-*j* event |
| 2 | Kernel normalisation | `A*g(s)` with `g` a density (A = branching ratio) vs unnormalised kernel (branching ratio = integral) | **yes** | kernel written as `A[i][j] * g_j(s)` with `g_j` a probability density, and `A[i][j]` defined as the expected number of direct children |
| 3 | Instrument index origin | 0-based vs 1-based | **yes** | labels in `events.csv` are 0, 1, 2; matrix index *i* = label *i* |
| 4 | Endogenous fraction definition | share of events triggered by any earlier event vs share triggered by recorded events only; realised vs expected; per instrument vs pooled | **yes** | per instrument; share of recorded events of that instrument that were triggered by an earlier event of any instrument, **recorded or not**, as opposed to background arrivals |
| 5 | Excitation across the close | carries over to next session vs reset | yes (minor) | the intensity is zero outside sessions; no event is triggered across the overnight gap |
| 6 | Meaning of outages | no events occurred vs events occurred but were not recorded | **yes** | during outages the process keeps running (events occur and can trigger later events) but nothing is recorded |
| 7 | Background model | any time-varying background vs a constrained one | **yes** (non-identifiable otherwise) | background = time-of-day **shape** (same in every session, may differ by instrument, smooth on timescales of an hour or longer) × **activity level** that is constant on each 15-minute block of a session; each level is an independent draw from one lognormal distribution per dataset (unknown parameters, same for all blocks, sessions and instruments); the background does not depend on past events |
| 8 | Kernel support | slow kernels allowed vs bounded | **yes** (slow kernels mimic the background) | `g_j` is zero beyond 600 s: every triggered event occurs within 10 minutes |
| 9 | Kernel family | exponential vs power-law vs nonparametric | **yes** (a single exponential fails) | **pinned**: `g_j(s)` ∝ `(1 + s/c_j)^-(1+gamma_j)` on `0 ≤ s ≤ 600`, zero beyond, unknown `c_j, gamma_j > 0`, depending only on the triggering instrument |
| 10 | Spectral radius | of A vs of A^T; largest abs eigenvalue | no (same eigenvalues) | not needed; the verifier recomputes it from the submitted matrix |
| 11 | Time units | seconds vs minutes | no for A and f (dimensionless) | state that times are seconds since 00:00 of the first day |
| 12 | Tie handling (identical timestamps) | — | no (ms resolution, essentially no ties) | none |
| 13 | Randomness in the estimator | — | no (verdict is on estimate accuracy) | none (optional: ask for deterministic output) |

## Not a convention: how the activity levels are estimated

The levels are part of the stated model, with a stated distribution, so the *estimand*
(`A`, `f`) is unambiguous. How to handle the ~1560 nuisance levels is a question of statistical
method, and the two obvious methods do not agree:

- **free parameters (fixed effects)** — the direct MLE of the stated model. With about 13
  events per cell this is the Neyman–Scott incidental-parameter problem: the fitted levels
  absorb part of the excitation and ρ comes out 0.05–0.13 too low (`fixed_effects` control);
- **random effects integrated out of the likelihood** — consistent; the reference solution.
  Two further consistent variants (a gamma instead of a lognormal mixing distribution, and a
  nonparametric exponential-mixture kernel) also pass, so the verdict does not depend on
  matching the reference's exact choices.

The calibration (`calibration.md`) documents both outcomes. This is difficulty in doing the
stated thing right, not an unstated modelling choice.

Withheld on purpose (normal for TB-Science): the numeric tolerances, the U-shape of the
background, the size of the level swings, and every hint about method (no "use random effects",
no "use EM").
