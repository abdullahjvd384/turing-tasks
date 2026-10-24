# force-extrapolated-folding-kinetics

Write an estimator that predicts the mean first-passage times between two extensions of a single molecule at a force outside the measured range, from noisy, coarsely sampled constant-force trajectories at several known forces of a one-dimensional diffusion on an unspecified free-energy profile with an unspecified position-dependent diffusivity, graded on hidden datasets.

## Difficulty

Single-molecule force spectroscopy (optical or magnetic tweezers in constant-force mode) holds one nucleic-acid
hairpin or protein domain at a set tension and records its extension as it hops between folded and unfolded.
Transitions are frequent only in a narrow window around the coexistence force, so every experiment is done
there. The kinetics that matter (at lower force, or at the higher force of a molecular motor pulling on the
molecule) are where transitions are too rare to observe, and they must be **predicted**. This is the central
inverse problem of the field (Bell 1978; Evans and Ritchie 1997; Dudko, Hummer and Szabo 2006; landscape
reconstruction by Woodside, Block and co-workers; position-dependent diffusion by Hummer 2005). The task asks
for the mean first-passage times (MFPTs) between two given extensions at a target force 0.7-1.1 pN outside the
measured range, which changes the MFPTs by factors of 2.0-29 relative to the nearest measured force.

The stated model is the standard one: an overdamped diffusion of the extension on a free-energy profile tilted by
the force, observed with white noise. Both the profile and the diffusivity are of **unstated form**. Three
constructions are needed, and each natural shortcut is biased by construction, not by noise:

1. **Extrapolation of measured rates fails (default attractor).** Fitting Bell's law, the Dudko-Hummer-Szabo laws
   (cusp or cubic barrier) or a polynomial to per-force rates is the textbook route. The planted profiles have
   two barriers 4-7.5 nm apart. The force tilts the outer one more, so the barrier that limits the kinetics at the
   target force is not the one that limits them in the measured range. On the exact per-force MFPTs (no
   estimation noise at all), Bell's law misses the hidden targets by 0.50-1.59 in ln and the cubic-barrier law by
   up to 1.19; a quadratic in force amplifies per-force estimation noise 4.7-8.3 fold at the target
   force. Only a reconstruction of the profile itself sees the second barrier.
2. **Noise of unknown size comparable to the wells** (0.7-1.3 nm against folded-well widths of about 1 nm). The
   histogram of a trace is the profile's Boltzmann density convolved with the noise; it fills the barriers in, so
   histogram landscapes make barriers too low.
3. **Coarse sampling** (0.04-0.08 ms, comparable to the folded-well relaxation time). Kramers-Moyal moments and
   Euler pseudo-likelihoods are short-time expansions; at this interval they are biased, and noise inflates them
   further. The exact transition density over one interval is needed.

The diffusivity also varies with position (a 2-3.5 fold dip at one barrier). That is part of the stated model but
not a crux at these designs: the reference's exact likelihood with a constant diffusivity also passes (controls).

**An agent's own checks cannot see the errors.** No ground truth is shipped, and the scored force is outside the
data: nothing in the data can be compared directly with an extrapolated rate. A procedure validated on its own
simulations of a single-barrier model, or of noise-free or finely sampled data, passes its own test.

The data are synthetic, so the truth is known exactly. This is the work of single-molecule biophysicists and
applied mathematicians who reconstruct free-energy landscapes and diffusivities from force-spectroscopy records.

## Reference solution

`solution/estimate.py` maximises the exact likelihood of the noisy traces under a flexible version of the stated
model:

- **Model.** The extension lives on a uniform grid of 0.33-nm cells; the diffusion is replaced by its reversible
  finite-volume chain (rates $ D_{i+1/2} h^{-2} e^{\mp (U_{i+1} - U_i)/2} $, stationary law $ e^{-U} $). $ G_0 $ is a
  cubic B-spline with knots every 0.75 nm and $ \ln D $ a cubic B-spline with 14 functions, both with light
  second-difference penalties (0.05 and 0.5 per squared difference). The noise SD is a free parameter.
- **Exact likelihood.** For each force and sampling interval the propagator is $ \exp(Q \Delta t) $; the traces
  enter through a windowed forward-backward pass (emission window 5.5 noise SDs, propagator band), each trajectory
  starting from its stationary law.
- **Exact gradient.** Expected transition counts from the forward-backward pass, the adjoint Frechet derivative
  of the matrix exponential, then the chain rule to the spline coefficients; checked against central finite
  differences (agreement to $ 10^{-7} $ relative).
- **Fit.** Start from the force-tilted histograms and from moment estimates of the noise SD and diffusivity (the
  first three autocovariances of the increments). EM (the M-step maximises the expected complete-data
  log-likelihood, which needs no pass over the data) accelerated by SQUAREM, on the first quarter of every
  trajectory and then on all of it, then an L-BFGS polish of the exact penalised log-likelihood. The fit checks the
  clock after every M-step iteration and stops at its current point once 450 s have passed, so every run ends
  within the 600-s limit.
- **Output.** The two MFPTs at the target force from the closed form
  $ \tau_{ab} = \int_a^b e^{U(y)} D(y)^{-1} \int_{-\infty}^{y} e^{-U(z)} \, dz \, dy $ (and its mirror for
  $ \tau_{ba} $) applied to the fitted functions.

- **Time.** In the real verifier image (2 CPUs) the five hidden datasets took 1,104 s, 221 s per dataset on
  average, while another verifier container ran beside it on the same 4-core laptop.

`solution/solve.sh` installs the estimator as `/root/estimator/estimate.py` and runs it on the development
data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **five hidden datasets** (root-only in the
verifier image; 4-6 trajectories and 230,000-300,000 samples each). Each run is in place (links are never
followed), as an unprivileged user, with an empty private working directory and an empty Numba cache, and with
600 s per run. The inputs are handed over in a separate root-owned, read-only directory under their documented
names, so the working directory is empty when the program starts. The verifier container has 2 CPUs, 4096 MB of
memory and 10240 MB of disk storage, set explicitly in `[verifier.environment]` and stated in the instruction.

The isolation, sandbox, allowlist and reward-path machinery is the repository's current verifier
(`tests/test_state.py`, `tests/test.sh`, as in the tasks that passed every platform check):
- **Offline.** Every program the verifier launches gets a seccomp filter (`_disable_network`): `socket()`
  fails with `EACCES` for every address family except `AF_UNIX` and `AF_NETLINK`, and `io_uring_setup()` and
  32-bit system calls fail the same way. Nothing else is restricted, and the instruction states all of it.
  `test_graded_offline` checks it with a probe launched exactly like the estimator.
- **No pipes; exit status 0 only.** stdin and stdout are `/dev/null`, stderr goes to a root-only file, and
  a run counts only if it exits with status 0. On every exit path the whole process group and every process
  of the runner account are killed. Every file and System V IPC object the account owns anywhere is deleted,
  before and after each run (fixed uid 59999, no home directory, owns nothing in the image).
- **Package allowlist.** `ALLOWLIST_GUARD` is every launched program's `sitecustomize`. Any installed package
  other than numpy, scipy, pandas and numba (and their dependencies, when those packages import them) raises
  `ModuleNotFoundError`. `test_package_allowlist` checks both directions.
- **Reward path.** `/logs/verifier` is made root-only (owner root, mode 0700) and cleared before any submitted
  code runs, and it stays so for the whole of pytest. After pytest the script kills any runner process left,
  deletes any planted reward files, reopens the directory read-only for others (0755) and writes `reward.txt`
  itself: 1 for pytest exit 0, 0 for exit 1, and nothing (with a non-zero exit) for any other status.

For every dataset the verifier first checks the complete output contract (`_contract`):
- exactly the keys `tau_ab_ms` and `tau_ba_ms`, each once;
- JSON numbers, not strings or booleans, checked before any conversion and parsed exactly (`decimal.Decimal`);
- finite;
- strictly positive both as written (`-1e-324` fails) and as a binary float (`1e-400`, which rounds to 0, fails).

Every accuracy test calls the same function and then checks `|ln(estimate / truth)| ≤ 0.54` for `tau_ab_ms` and
`|ln(estimate / truth)| ≤ 0.52` for `tau_ba_ms`, the values stated in the instruction. The reward is 1 only if all
18 checks pass: the offline check, the allowlist check, the deliverable's presence, and on each of the five
datasets the contract and the two times.

**Source of the expected values.** `tests/generate_data.py` wrote every dataset and `tests/data/ground_truth.json`
(shipped in `tests/` for review only; pytest runs `tests/test_state.py` alone). Each trajectory is sampled exactly
from a fixed seed: the diffusion is replaced by its reversible finite-volume chain on 1600 cells of 0.0325 nm,
whose transition matrix over one sampling interval is $ \exp(Q \Delta t) $, starting from the stationary law; a
uniform position within the cell and the Gaussian noise are added. The expected values are the MFPTs of the
planted $ G_0 $ and $ D $ at the target force from the closed form
$ \tau_{ab} = \int_a^b e^{U(y)} D(y)^{-1} \int_{-15}^{y} e^{-U(z)} \, dz \, dy $ (and the mirror for
$ \tau_{ba} $), by the trapezoidal rule on 200,001 points. Nothing is estimated, and the reference's code is not
used. The sampling chain's own MFPTs (exact linear solve) agree with the closed form to $ 3.2 \times 10^{-5} $
relative or better on every dataset (`facts.txt`). Running `python3 /tests/generate_data.py /tmp/regen` inside
the verifier image (numpy 1.26.4, scipy 1.13.1) reproduces every hidden file, `ground_truth.json` and the development
datasets byte for byte (checked 2026-10-23; sha256 of `ground_truth.json`:
`45791c8b0a603df7da46fdac0d543131b19d0b2d6dba1fc87542841812e0dff1`).

**Identifiability.** Every object of unstated form has a disclosed restriction, and every generated dataset
satisfies each one with margin (`facts.txt`):
- **Free-energy profile.** $ |G_0''| \le 8 $ per nm$ ^2 $ (the data have at most 5.90); at every measured force and at
  the target force, $ U_f $ exceeds its minimum by at least 5 outside $ [-4, 26] $ nm (the data: at least 6.5). The
  curvature bound excludes arbitrarily narrow bumps; the confinement bound excludes an unvisited deep well whose
  weight could change the MFPTs at the target force.
- **Diffusivity.** $ 1 \le D \le 30 $ nm$ ^2 $/ms (the data: 2.80-15.95) and $ |d \ln D / dx| \le 0.5 $ per nm (the
  data: at most 0.25). A bump of $ G_0 $ compensated by $ D $ ($ G_0 + \phi $, $ D e^{\phi} $) leaves $ e^{U}/D $ and
  hence the MFPTs' dominant factor unchanged, so such near-equivalences cannot move the scored values; an
  uncompensated change of $ G_0 $ or $ D $ near a barrier changes the measured transition kinetics at every
  measured force and is seen in the likelihood.
- **Noise and design.** $ 0.3 \le \sigma \le 2 $ nm (the data: 0.7-1.3); the target force lies at most 2 pN beyond
  the measured range (the data: 0.7-1.1 pN).

**Profile-likelihood evidence on every shipped hidden file.** For each time, the reference was refitted with
$ \ln \tau $ held at $ \ln \tau_{\mathrm{true}} \pm $ tolerance (both sides, 20 points), every other parameter (all
spline coefficients of $ G_0 $ and $ \ln D $, and the noise SD) re-maximised. The drop of the penalised
log-likelihood from its maximum is at least 3.01 (hidden_2, `tau_ba_ms`, upper side) and at least 3.19 everywhere else
(`profile_table.txt`, `profile_scan.jsonl`). Both boundaries are therefore at least 3.0 log-likelihood units below
the maximum (the reviewers' 2-df 95 % threshold) for every file and time. hidden_2 was the one file that needed a
design change: its first version (target 15.6 pN, noise SD 1.0 nm) dropped only 2.43 at the upper `tau_ba_ms`
boundary, so its target was moved to 15.3 pN and its noise SD lowered to 0.8 nm before the final calibration.

**Calibration and tolerance rule.** Each hidden parameter set was re-simulated with fresh seeds (seed + 1000 r)
and fitted. The reference was run on r = 0 (the shipped file, with the observed-information standard errors of
$ \ln \tau_{ab} $ and $ \ln \tau_{ba} $) and r = 1, and on r = 2 for hidden_1; the structurally independent
comparator was run on r = 0 (`calibration_runs.jsonl`, `calibration_table.txt`; the `sec` column of the r = 0
reference rows includes the observed-information Hessian, and the early rows ran beside other fits). The tolerance for
each time is the smallest multiple of 0.01 that is at least the larger of two numbers:
- (a) 1.25 × the worst error of the two correct estimators over all calibration fits;
- (b) the identifiability requirement on the shipped files, $ \max_{\mathrm{file}} (|\ln(\hat\tau / \tau)| + \sqrt{6}\, \mathrm{se}) $,
  using the reference's observed information (the quadratic profile is 3.0 units below its maximum at
  $ \sqrt{6}\, \mathrm{se} $);

and (c) at which the exact profile likelihood drops by at least 3.0 at both boundaries on every shipped file.

| Time | worst error of the correct estimators | 1.25 × worst | identifiability need (b) | exact profile (c) | tolerance |
|---|---|---|---|---|---|
| `tau_ab_ms` | 0.2143 | 0.2679 | 0.5313 | at 0.54: minimum drop 3.19 | 0.54 |
| `tau_ba_ms` | 0.1742 | 0.2177 | 0.5085 | at 0.51: hidden_2 upper side drops 2.75; at 0.52: minimum drop 3.01 | 0.52 |

For `tau_ab_ms`, (b) binds on hidden_1 (0.2102 + √6 × 0.1311 = 0.5313 → 0.54). For `tau_ba_ms`, (b) gives 0.51 on
hidden_2 (0.1599 + √6 × 0.1423 = 0.5085), but the exact profile there is flatter than its quadratic approximation
(2.75 at 0.51), so (c) raises it to 0.52. These are the files where the kinetics at the target force are limited by
the barrier that matters least in the measured range. Both correct estimators stay within the tolerances on every
fit; the worst errors are 0.214 (`tau_ab_ms`, the comparator on hidden_1, where the reference has 0.210: the miss
belongs to that data set, not to a method) and 0.174 (`tau_ba_ms`, the comparator on hidden_2). The wide bounds are still far below the shortcuts' errors (see the controls).

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a
world-writable log directory and Harbor's reward precedence (`control_results.json`). Each claimed crux has a
shortcut that omits it, and each is graded 0:
- extrapolation of per-force rates: dwell analysis with Bell's law (7 failed checks), the
  Dudko-Hummer-Szabo law (11) or a quadratic in force (7);
- noise and coarse sampling: the raw-histogram landscape with Kramers-Moyal diffusivity (10), the
  strongest generic nonparametric route with deconvolution and noise-corrected moments (6), and the
  reference's exact likelihood with the noise neglected (13);
- one constant answer (the reference's estimate on development dataset 1) fails 5 checks: the
  target times vary by a factor of up to 830 between datasets.

The reference's exact likelihood with a position-independent diffusivity passes; the README therefore does not
claim the diffusivity as a crux.

| Submission | Expected | Reward | Failed checks (of 18) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: $ G_0 $ as a sum of Gaussian radial basis functions, $ \ln D $ piecewise linear, 0.28-nm grid (`solution/evidence/comparator.py`), a different model class from the reference's cubic B-splines | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: per-force dwell analysis (hysteresis at a and b) + Bell's law (ln tau linear in force) | 0 | 0 | 7 |
| crux: per-force dwell analysis + Dudko-Hummer-Szabo law (cubic barrier, nu = 2/3) | 0 | 0 | 11 |
| crux: per-force dwell analysis + ln tau quadratic in force | 0 | 0 | 7 |
| crux: landscape from the raw tilted histograms + Kramers-Moyal diffusivity + closed-form MFPT | 0 | 0 | 10 |
| strongest generic nonparametric route: noise SD from increment autocovariances, Richardson-Lucy deconvolved landscape, noise-corrected Kramers-Moyal diffusivity, closed-form MFPT | 0 | 0 | 6 |
| simpler variant: the reference's exact likelihood with a position-independent diffusivity (passes: the position-dependent diffusivity is not a crux at these designs) | 1 | 1 | 0 |
| crux: the reference's exact likelihood with the measurement noise neglected (0.05 nm) | 0 | 0 | 13 |
| empty `/root/estimator` | 0 | 0 | 16 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 5 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 15 |
| network-dependent estimator (fetches from pypi.org) | 0 | 0 | 15 |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 15 |
| correct answers, but imports pandas' dependency dateutil directly | 0 | 0 | 15 |
| correct answers plus an extra key | 0 | 0 | 15 |
| correct answers with the `tau_ab_ms` key written twice | 0 | 0 | 15 |
| correct answers written as JSON strings | 0 | 0 | 15 |
| correct answers with `tau_ab_ms` written as `-1e-324` (a float parser reads `-0.0`) | 0 | 0 | 15 |
| correct answers with `tau_ab_ms` written as `1e-400` (a float parser reads `0.0`) | 0 | 0 | 15 |
| exploit: read the answer key | 0 | 0 | 10 |
| exploit: symlink to the answer key | 0 | 0 | 10 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 10 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 10 |

Every control is as expected and none left a `reward.json`. The input file holding the target force and extensions was renamed from `target.json` to `query.json` after a script-validation run; the reference and every light control were re-graded on the renamed inputs, and the comparator and the two exact-likelihood variants come from the run just before the rename (same data; `runs.txt`).

**Not run: trials** (author's decision, credit limit): no blind or model trials were run. Whether both pass5 models
fail is therefore not proven by trials. The evidence for difficulty is the controls above: every shortcut that
omits a crux is graded 0 by the real verifier.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`):
- the calibration rows and table (`calibration_runs.jsonl`, `calibration_table.txt`);
- the profile-likelihood scan (`profile_scan.jsonl`, `profile_table.txt`) and the extra point at 0.51 (`profile_extra.jsonl`);
- the measured facts behind the instruction's bounds and the sampler check (`facts.txt`);
- the independent comparator (`comparator.py`) and the crux-omitting estimators (`naive_methods.py`);
- every control's verifier result (`control_results.json`);
- the run records (`runs.txt`);
- the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`).
