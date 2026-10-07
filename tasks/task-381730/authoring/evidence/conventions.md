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
| 7 | Background vs excitation identifiability | any time-varying background vs a constrained one | **yes** (non-identifiable otherwise) | background: deterministic, not history-dependent; its time-of-day **shape** is the same in every session (unknown, may differ by instrument), smooth on timescales of an hour or longer; **nothing is assumed about its overall level in each session** |
| 8 | Kernel support | slow kernels allowed vs bounded | **yes** (slow kernels mimic the background) | `g_j` is zero beyond 600 s: every triggered event occurs within 10 minutes |
| 9 | Kernel family | exponential vs power-law vs nonparametric | **yes** (a single exponential fails) | **pinned**: `g_j(s)` ∝ `(1 + s/c_j)^-(1+gamma_j)` on `0 ≤ s ≤ 600`, zero beyond, unknown `c_j, gamma_j > 0`, depending only on the triggering instrument. This was withheld in v2/v3 and flagged by the auto-reviewer as an unresolved verdict-changing convention (DQ §11), so it is now stated |
| 10 | Spectral radius | of A vs of A^T; largest abs eigenvalue | no (same eigenvalues) | not needed; the verifier recomputes it from the submitted matrix |
| 11 | Time units | seconds vs minutes | no for A and f (dimensionless) | state that times are seconds since 00:00 of the first day |
| 12 | Tie handling (identical timestamps) | — | no (ms resolution, essentially no ties) | none |
| 13 | Randomness in the estimator | — | no (verdict is on estimate accuracy) | none (optional: ask for deterministic output) |

Withheld on purpose (normal for TB-Science): the numeric tolerances, the U-shape of the
background, and every hint about method (no "use a time-varying baseline", no "use EM").
