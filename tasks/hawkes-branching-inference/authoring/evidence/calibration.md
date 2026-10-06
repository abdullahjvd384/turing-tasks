# Tolerance calibration

**Ground truth source.** Everything is known by construction from the generator
(`authoring/provenance/generate_data.py`). The branching matrix and spectral radius are the
generating parameters. The endogenous fraction is the realised share of recorded events whose
simulated parent exists. No expected value comes from the oracle.

**Procedure** (`calibrate.py`, raw rows in `calibration_runs.jsonl`). For each of the 9
parameter sets (3 dev, 6 hidden), 100 fresh datasets are simulated with the same parameters and
new seeds. Each is fitted by four estimators, and three errors are recorded against that
replicate's own truth:

- `maxA` = max_ij |A_hat − A|
- `rho` = |ρ(A_hat) − ρ(A)|
- `maxf` = max_i |f_hat_i − f_i|

The four estimators are:

- `oracle`: the reference solution.
- `const`: constant background per instrument, the naive fit.
- `per_session`: a separate 13-bin background for every session (over-flexible).
- `gaps_ignored`: the oracle model with outages treated as recorded time with no events.

`summarize_calibration.py` turns the rows into `calibration_table.md`.

## Chosen tolerances

| Quantity | Tolerance | Oracle worst case over 900 replicates | Oracle p99 (worst spec) | Naive constant-background fit |
|---|---|---|---|---|
| branching-matrix entry | **0.15** | 0.106 (hidden 4) | 0.097 | median 0.14–0.68 by spec |
| spectral radius | **0.12** | 0.104 (hidden 4) | 0.098 | **min** 0.165–0.898 by spec |
| endogenous fraction | **0.16** | 0.147 (hidden 4) | 0.146 | **min** 0.174–0.906 by spec |

How the values were chosen:

- **Correct method.** Each tolerance sits above the reference estimator's largest error across
  all 900 replicates, so it passes all six hidden specifications in **100%** of replicates.
- **Hardest case.** Hidden dataset 4 has no true excitation and drives the tolerances. With the
  branching ratio at its lower boundary of 0, the decay rate is unidentified, and unpenalised
  MLE produces small spurious entries with a heavy upper tail. Plain MLE is the field-standard
  estimator, so the tolerances are set to admit it. On the fixed hidden-4 realisation, the
  oracle's largest entry error is 0.138, within the 0.15 bar.
- **Other datasets.** On the remaining 8 datasets the oracle's worst errors are ≤ 0.085
  (entries), ≤ 0.089 (ρ) and ≤ 0.099 (f).
- **Flawed methods.** Each flawed estimator fails at least one hidden dataset in **every**
  replicate (0% overall pass rate):
  - `const`: 0% pass on every specification.
  - `gaps_ignored`: 0% on 5 of 6 hidden specifications.
  - `per_session`: 0–51% per specification, never all six together.

| Estimator | P(passes all 6 hidden specs in a replicate) |
|---|---|
| oracle | 100% |
| const | 0% |
| per_session | 0% |
| gaps_ignored | 0% |

**Scientifically wrong just outside tolerance.** Hidden dataset 2 has ρ = 0.627. A submission
reporting ρ ≈ 0.75 would claim self-excitation strong enough to change the market-stability
conclusion, and it fails the spectral-radius bar. A submission that says 62% of an
instrument's flow is endogenous when the truth is 44% also fails, at |Δf| = 0.18 > 0.16.
`control_results.json` contains the graded artifacts.

## Change log

- Hidden dataset 4 was regenerated with about 1.8× the background rate (42k recorded events),
  to reduce the sampling noise of the zero-excitation case. Its 100 replicates were then re-run.
  The other eight specifications were not changed: their generator seeds are fixed per dataset.
