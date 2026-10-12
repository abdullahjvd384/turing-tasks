# tully-fisher-malmquist-calibration

Write an estimator that recovers the zero-point and slope of the forward Tully–Fisher relation, and quantiles of the scatter about it, from flux-limited redshift surveys with line-width errors, an unspecified line-width-dependent scatter distribution and peculiar velocities, graded on hidden surveys.

## Difficulty

Calibrating the Tully–Fisher (TF) relation, galaxy luminosity against HI rotation width, is a
rung of the extragalactic distance ladder. Its zero-point sets TF distances and hence $H_0$, and
the scatter about it sets the error of every TF distance and the size of the selection-bias
corrections.

The data are flux-limited redshift surveys: every spiral brighter than a B-band limit within a
velocity window, with measured magnitudes, measured line widths (both with stated per-galaxy
errors) and redshifts. The targets are properties of the parent population at **true** line
width $\eta$:
- the **forward** relation, the mean absolute magnitude $a + b(\eta - 2.5)$;
- the 10th and 90th percentiles of the scatter about it at $\eta$ = 2.35, 2.55 and 2.75.

The deliverable is an estimator, graded on six unseen surveys of 20,000–24,000 galaxies.

Everything needed for a unique answer is stated: the selection rule, the error model, the
distance convention and the peculiar-velocity law. Two things are left open: the line-width
function, and **the distribution of the scatter**, of which the instruction only says that it
"is not given and may change with $\eta$". The crux is layered.

1. **Selection and errors in variables stack.** The magnitude limit truncates the response, so
   at fixed width faint galaxies are missing (Malmquist bias). The line widths carry errors, so
   a fit on the measured width is attenuated.
   - Fixing only one of these is badly wrong: OLS, inverse regression ("the inverse TF is
     Malmquist-free") and raw percentiles of the observed residuals all fail by large factors.
   - The correct approach is a selection-corrected likelihood that integrates over the true
     width (Schechter 1980; Willick et al. 1997; Kelly 2007), and over the true distance with
     the homogeneous $r^2$ prior, because `cz` contains peculiar velocities.
2. **The selection correction depends on the whole scatter distribution near the limit, and
   that distribution changes back and forth along the line-width axis.**
   - The spread grows for slow rotators (Giovanelli et al. 1997, who warn that a single scatter
     figure "can lead to erroneous bias corrections").
   - The population is a hidden mix of normal star-forming discs and an under-luminous
     population 1.10–1.25 mag fainter in B at fixed rotation (cf. Rubin et al. 1985 for the
     type dependence of the B-band relation). The under-luminous population dominates, except
     in one or two bands of line width about 0.1 dex wide where normal discs take over. The
     shape of the scatter therefore switches within 0.05 dex, and the skewness changes sign up
     to four times.
   - **The bands lie between the graded line widths.** All three graded widths sit on the
     plateau, so nothing in the task says where the structure is, or that there is any.
3. **Every natural resolution is too coarse, and the agent's own checks cannot show it.**
   - Asked for scatter quantiles at three widths, the default is a scatter model that varies
     smoothly with $\eta$: parameters linear in $\eta$, a low-order polynomial, or knots at the
     graded widths. Such a model averages plateau and band. It then misses the graded
     quantiles by 0.14–0.34 mag and biases the slope, although all the data near the graded
     widths are fitted.
   - The development surveys contain the same kind of structure at less than half the
     magnitude offset. There a fixed-shape, a monotonic and a three-knot model reproduce all
     eight targets within 0.05, and a simulator that encodes the same smooth assumption
     confirms the choice.
   - A fully assumption-free route (a free histogram of the population) resolves the bands but
     cannot see the faint galaxies the flux limit removes, so its conditional means and its
     slope are biased.
   - The cure is to assume nothing about how the scatter varies with $\eta$ while keeping the
     structural constraints that are stated (zero mean at every $\eta$, a linear mean
     relation), and to resolve the line-width axis as finely as the line-width errors allow.
4. **No shortcut.** A flux-limited survey has no distance-limited subsample, and no cut removes
   the truncation. Every flawed fit runs without complaint and returns a plausible relation.

The data are synthetic, so the truth is known by construction. This is work for observational
cosmologists and statisticians who handle truncated, error-laden samples.

## Reference solution

`solution/estimate.py` maximises the selection-corrected likelihood of each galaxy's
(`mag`, `logw`) given its `cz`:

- **True distance integrated out.** The prior is $p(r \mid cz) \propto r^2\,N(cz;\,r,\sigma_v^2)$
  (homogeneous Malmquist). Nearby galaxies ($cz < 12\,\sigma_v$) get a 25-node quadrature,
  distant ones a moment-matched normal in $\mu$.
- **True width integrated out.** This uses a 0.012-dex grid and the per-galaxy `logw_err`. The
  line-width function is a free log-density, piecewise linear on 12 knots.
- **Scatter.** It is a zero-mean mixture of two normal populations:
  - the faint population has fraction $f(\eta)$ and offset $\Delta \ge 0$;
  - **nothing is assumed about how $f$ changes with $\eta$**: its logit is piecewise linear on
    17 knots 0.05 dex apart (about the size of the line-width errors), with a free value at
    every knot;
  - the means $-f\Delta$ and $(1-f)\Delta$ keep $E[M \mid \eta] = a + b(\eta - 2.5)$ exactly;
  - the spread $\sigma(\eta)$ is log piecewise linear on 5 knots.
- **Selection.** The denominator integrates $P(\text{mag} \le \text{limit})$ over the same width
  grid and distance nodes. It depends on a galaxy only through (limit $-\,\mu$, variance), so
  it is tabulated once per evaluation and interpolated, with exact gradients through the
  table.
- **Fit.**
  - Maximum likelihood by L-BFGS-B with the analytic gradient (numba, two threads).
  - A one-population fit gives the starting values.
  - The mixture is started twice, with an equal split and with a fraction rising with $\eta$,
    and the better likelihood is kept. The one-population solution ($\Delta = 0$) is a
    stationary point.
- **Output.** The zero-point, the slope, and the 10th and 90th percentiles of the fitted
  mixture at $\eta$ = 2.35, 2.55 and 2.75.

RUNTIME_SENTENCE `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on
the development surveys.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden surveys**:
- the surveys are root-only in the verifier image and hold 20,000–24,000 galaxies each;
- the program runs in place (links never followed), as an unprivileged user, in a fresh
  private working directory with an empty Numba cache, without network, 600 s per run;
- the verifier container has the same resources as the agent environment (2 CPUs, 4 GB), set
  explicitly in `[verifier.environment]`;
- all that user's processes are killed after each survey;
- both images are pinned to the same `python:3.11-slim` digest.

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`.
1. Before any submitted code runs, `tests/test.sh` and the test module make the directory
   root-owned and not writable by the runner, and delete any planted reward files.
2. After pytest, when every runner process is dead, the script deletes them again.
3. It then writes the only reward: 1 if pytest exits 0, 0 if it exits 1. Any other status is a
   verifier fault: no reward is written and the script fails loudly.

**Checks.** One contract function is called first by every test of a survey: the output is a
JSON object with exactly the keys `zero_point`, `slope` and `scatter_quantiles`; the first two
are finite JSON numbers; the third is a list of 3 lists of 2 finite JSON numbers (strings,
booleans, extra or missing keys and other shapes are rejected before any conversion). The
accuracy checks, with the tolerances stated in the instruction, are:
- `|zero_point − a| ≤ 0.03` mag;
- `|slope − b| ≤ 0.13` mag/dex;
- every one of the six scatter quantiles within `0.15` mag of its true value.

The reward is 1 only if all 25 checks pass (the program exists; contract, zero-point, slope and
quantiles for each of six surveys).

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every
hidden survey and `tests/data/ground_truth.json`. It is shipped in `tests/` for review only;
pytest runs `tests/test_state.py` alone.
- It simulates each survey from a fixed seed: positions uniform in volume, peculiar
  velocities, a modified-Schechter line-width function, the two-population scatter with its
  bands, the stated errors and the stated selection.
- The expected values are the generating $a$ and $b$ and the exact quantiles of the generating
  two-population mixture at the three line widths (bisection on its distribution function).
  Nothing is estimated.
- Running `python3 /tests/generate_data.py /tmp/regen --only hidden` inside the verifier image
  (numpy 1.26.4) reproduces all six hidden surveys and `ground_truth.json` byte for byte
  (checked 2026-10-12; sha256 of `ground_truth.json`: `cd99ea73…7d3bbfa`; log in
  `solution/evidence/regen_check.log`).

**Calibration and tolerances.** Each hidden parameter set was re-simulated with fresh seeds (6
replicates) and fitted by every estimator below; each fit is scored like a hidden survey.
**Tolerance rule:** each tolerance is the smallest value on a grid (0.005 mag for `zero_point`
and the quantiles, 0.01 mag/dex for `slope`) that is at least 1.25 × the reference's worst error
and at least the positive variant's worst error, so that both correct estimators pass every
survey of every replicate.
- zero_point: max(1.25 × 0.0208, 0.0190) = max(0.0260, 0.0190) = 0.0260, giving **0.03**
  (`TOL_ZP`);
- slope: max(1.25 × 0.1039, 0.0937) = max(0.1298, 0.0937) = 0.1298, giving **0.13**
  (`TOL_SLOPE`);
- quantiles: max(1.25 × 0.1181, 0.1057) = max(0.1476, 0.1057) = 0.1476, giving **0.15**
  (`TOL_Q`).

CAL_TABLE

REAL_PARAGRAPH

CONTROLS_SECTION

TRIALS_SECTION

RUNS_SECTION

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never
see `solution/`):
- the calibration rows (`calibration_runs.jsonl`) and table (`calibration_table.md`);
- every named estimator and all 54 crux-free combinations on the six hidden surveys
  (`real_hidden_runs.jsonl`);
- every control's verifier result (`control_results.json`) and the verifier's grade of the
  blind-trial programs (`trial_verifier_results.json`);
- the blind-trial notes and grades (`blind_trials.md`, `blind_trial_grades.json`);
- the run records (`runs.md`) and the byte check (`regen_check.log`).
