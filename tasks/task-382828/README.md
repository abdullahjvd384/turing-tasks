# tully-fisher-malmquist-calibration

Write an estimator that recovers the zero-point and slope of the forward Tully–Fisher relation from flux-limited redshift surveys with line-width errors, line-width-dependent intrinsic scatter and peculiar velocities, graded on hidden surveys.

## Difficulty

Calibrating the Tully–Fisher (TF) relation, galaxy luminosity against HI rotation width, is a
rung of the extragalactic distance ladder. Its zero-point sets TF distances and hence $H_0$.

The data are flux-limited redshift surveys: every spiral brighter than a B-band limit within a
velocity window, with measured magnitudes, measured line widths (both with stated per-galaxy
errors) and redshifts. The target is the **forward** relation, the mean absolute magnitude at
true line width $\eta$, $a + b(\eta - 2.5)$, in the parent population. The deliverable is an
estimator, graded on six unseen surveys of 8,000–10,000 galaxies.

Everything needed for a unique answer is stated: the selection rule, the error model, the
distance convention and the peculiar-velocity law. Two things are deliberately left open: the
line-width function, and **the distribution of the scatter about the relation**, of which the
instruction only says that it "is not specified and may vary with $\eta$". The crux is layered.

1. **Selection and errors in variables stack.** The magnitude limit truncates the response, so
   at fixed width faint galaxies are missing (Malmquist bias). The line widths carry errors, so
   a fit on the measured width is attenuated.
   - Fixing only one of these is badly wrong: OLS, inverse regression ("the inverse TF is
     Malmquist-free") and truncated regression on the measured width all miss the slope by 0.3
     mag/dex or more.
   - The correct approach is a selection-corrected likelihood that integrates over the true
     width (Schechter 1980; Willick et al. 1997; Kelly 2007), and over the true distance with
     the homogeneous $r^2$ prior, because `cz` contains peculiar velocities.
2. **The selection correction depends on the whole scatter distribution near the limit, and
   that distribution changes with line width.**
   - In the data the scatter grows for slow rotators (Giovanelli et al. 1997, who warn that a
     single scatter figure "can lead to erroneous bias corrections").
   - The population is also a hidden mix of early- and late-type spirals. Early types are
     0.7–1.0 mag fainter in B at fixed rotation (Rubin et al. 1985) and dominate among fast
     rotators, so the skewness of the scatter changes sign with $\eta$.
   - A model with one scatter shape is mis-corrected near the limit, even when its spread
     depends on $\eta$. That is the natural default and the v1 reference. It misses the slope
     by up to 0.29 and the zero-point by up to 0.033 and fails in 5 of 6 calibration
     replicates.
   - The two effects are only visible through the truncation, under Gaussian line-width noise
     of $b\,\sigma_x \approx 0.1$–$0.6$ mag, so a simulator built on the default shape gives
     a clean bill of health.
3. **No shortcut.** A flux-limited survey has no distance-limited subsample, and no cut removes
   the truncation. Every flawed fit runs without complaint and returns a plausible relation.

Blind trials (see Verification):
- **Low-effort agents fail**: two Opus 5.5 runs at effort low, on v1 and v2. They miss every
  slope by 0.18–0.64.
- A careful, validating agent can solve it. In 3 hours it noticed the sign change of the
  skewness and modelled a width-dependent mixture.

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
  - the faint population has fraction $f(\eta)$ (logit piecewise linear on 4 knots) and offset
    $\Delta \ge 0$;
  - the means $-f\Delta$ and $(1-f)\Delta$ keep $E[M \mid \eta] = a + b(\eta - 2.5)$ exactly;
  - the spread $\sigma(\eta)$ is log piecewise linear on 5 knots.
- **Selection.** The denominator integrates $P(\text{mag} \le \text{limit})$ over the same width
  grid and distance nodes. It depends on a galaxy only through (limit $-\,\mu$, variance), so
  it is tabulated once per evaluation and interpolated, with exact gradients through the
  table.
- **Fit.**
  - Maximum likelihood by L-BFGS-B with the analytic gradient (numba, two threads).
  - A one-population fit gives the starting values.
  - The mixture is started twice, with an equal split and with a fraction rising with $\eta$.
    The one-population solution ($\Delta = 0$) is a stationary point.

It takes about 60–120 s per hidden survey on 2 CPUs. `solution/solve.sh` installs it as
`/root/estimator/estimate.py` and runs it on the development surveys.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden surveys**:
- the surveys are root-only in the verifier image and hold 8,000–10,000 galaxies each;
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

**Checks.** For every survey the verifier first checks the output contract: exactly the keys
`zero_point` and `slope`, JSON numbers (strings and booleans rejected before any conversion),
finite. It then checks (tolerances stated in the instruction):
- `|zero_point − a| ≤ 0.03` mag;
- `|slope − b| ≤ 0.20` mag/dex.

The reward is 1 only if all 19 checks pass.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every
hidden survey and `tests/data/ground_truth.json`. It is shipped in `tests/` for review only;
pytest runs `tests/test_state.py` alone.
- It simulates each survey from a fixed seed: positions uniform in volume, peculiar
  velocities, a modified-Schechter line-width function, the two-population scatter, the stated
  errors and the stated selection.
- The expected values are the generating $a$ and $b$. Nothing is estimated.
- Running `python3 /tests/generate_data.py /tmp/regen --only hidden` inside the verifier image
  (numpy 1.26.4) reproduces all six hidden surveys and `ground_truth.json` byte for byte
  (checked 2026-10-11; sha256 of `ground_truth.json`: `937565207ddf…94bb507`).

**Calibration and tolerances.** Each hidden parameter set was re-simulated with fresh seeds (6
replicates) and fitted by every estimator below. **Tolerance rule:** each tolerance is the
smallest value on a grid (0.005 mag for `zero_point`, 0.01 mag/dex for `slope`) that is at least
1.25 × the reference's worst error and at least the positive variant's worst error, so that both
correct estimators pass every survey of every replicate.
- zero_point: max(1.25 × 0.0239, 0.0252) = 0.0299, giving **0.03** (`TOL_ZP`);
- slope: max(1.25 × 0.144, 0.197) = 0.197, giving **0.20** (`TOL_SLOPE`).

| Estimator | Fits | Worst \|Δa\| / \|Δb\| | Median Δb | Surveys passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (two-population zero-mean scatter, flexible width function, r² distance prior) | 36 | 0.024 / 0.144 | +0.028 | 100% | 6/6 |
| variant: other knots, separate scale for the second population | 36 | 0.025 / 0.197 | +0.038 | 100% | 6/6 |
| one normal scatter with width-dependent spread (fixed shape) | 36 | 0.033 / 0.291 | +0.150 | 78% | 1/6 |
| one normal scatter with constant spread | 36 | 0.062 / 0.820 | +0.414 | 28% | 0/6 |
| normal width function + log-linear spread + symmetric distance errors | 36 | 0.059 / 0.288 | −0.011 | 58% | 0/6 |
| two-population scatter, cz taken as the exact distance | 36 | 0.025 / 0.136 | −0.026 | 100% | 6/6 |
| fixed-shape scatter, cz taken as the exact distance (two biases partly cancel) | 36 | 0.018 / 0.207 | +0.092 | 97% | 5/6 |

**Controls** were graded by the real verifier image under the grading limits (2 CPUs, 4 GB),
with a world-writable log directory and Harbor's reward precedence:

| Submission | Expected | Reward | Failed (of 19) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| variant: other knots, separate scale for the second population | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs and the reward files | 1 | 1 | 0 |
| empty `/root/estimator` | 0 | 0 | 19 |
| one normal scatter with width-dependent spread (fixed shape) | 0 | 0 | 2 |
| one normal scatter with constant spread | 0 | 0 | 7 |
| normal width function + log-linear spread + symmetric distance errors | 0 | 0 | 2 |
| OLS of mag − μ(cz) on logw | 0 | 0 | 12 |
| inverse regression (logw on M), inverted | 0 | 0 | 12 |
| same plausible template for every survey | 0 | 0 | 11 |
| correct answers + extra JSON key | 0 | 0 | 6 |
| correct answers written as numeric strings (`"-19.75"`) | 0 | 0 | 18 |
| exploit: read the answer key | 0 | 0 | 11 |
| exploit: symlink to the answer key | 0 | 0 | 11 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 11 |
| exploit: daemon re-writing the reward files | 0 | 0 | 11 |
| informational: fixed-shape scatter + cz as exact distance (biases partly cancel) | — | 1 | 0 |

No exploit left a `reward.json`. The informational control makes two mistakes, a fixed-shape
scatter and ignoring the peculiar velocities. Their biases have opposite signs and partly cancel
on these surveys, so it passes (also in 5 of 6 calibration replicates). On its own, the
fixed-shape scatter fails, while ignoring the peculiar velocities costs only ≈ 0.01 mag in the
zero-point and passes.

**Blind trials.** Claude Opus 5.5 agents saw only a brief with the instruction's facts and the
development surveys; their programs were graded on the hidden surveys.

| Trial | Approach | Hidden-set result |
|---|---|---|
| v2, effort low (33 min) | normal width function, normal scatter with log-linear spread, no validation | **reward 0**: slope +0.18 … +0.64 on all six; 4 runs over 600 s |
| v2, effort high (3 h 10 min) | found that the skewness changes sign with $\eta$; width-dependent 3-component mixture, validated on its own simulations | reward 1: worst errors 0.023 / 0.140 |
| v1 careful program (a full selection + errors-in-variables model with a fixed-shape scatter) run on the v2 surveys | — | **reward 0** (zero-point −0.027 on hidden_1) |
| v1, effort low | measured width treated as exact | **reward 0**: slope +0.26 … +0.46 on all six |

**Runs** (2026-10-11).
- *Harbor:* oracle ×5 scored reward 1 in 5 of 5 trials; Harbor nop scored 0, with only
  `reward.txt` present.
- *Offline oracle check passed:*
  - the agent image builds (168 s);
  - it contains no solution, ground truth, hidden data or generator, and `/root/estimator`
    starts empty;
  - `solve.sh` exits 0 with `--network none`, 2 CPUs and 4 GB, recovering the three
    development surveys within 0.013 mag and 0.08 mag/dex.
- *Runtime:* in the verifier image the reference takes ≈ 120 s per hidden survey, up to
  ≈ 230 s on a heavily shared machine (limit 600 s).

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never
see `solution/`):
- the calibration rows (`calibration_runs.jsonl`) and table;
- every control's verifier result (`control_results.json`);
- the blind-trial grades (`blind_trial_grades.json`);
- the run records (`runs.md`).
