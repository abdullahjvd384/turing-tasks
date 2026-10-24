# force-extrapolated-folding-kinetics

Write an estimator that predicts the mean first-passage times between two extensions of a single molecule at a force outside the measured range, from noisy, coarsely sampled constant-force trajectories at several known forces of a molecule that folds and unfolds along two unrecorded parallel paths with unspecified free-energy profiles and an unspecified position-dependent diffusivity, graded on hidden datasets.

## Difficulty

Force spectroscopy measures folding kinetics only near the coexistence force; the kinetics at other forces must be
predicted (Bell; Dudko, Hummer and Szabo; landscape reconstruction by Woodside and Block). Here the molecule folds and
unfolds along **two parallel paths** with transition states at different extensions (path 1 near 3.5 nm, path 2 near
11 nm), and the path is never recorded. Cruxes:
1. **One-path models are wrong by construction.** The extension's potential of mean force is the lower envelope of
   the two paths, with no barrier as high as either path's; a one-path diffusion fitted to it (even exactly, with
   nonparametric profile and diffusivity) mis-predicts the kinetics already at the measured forces. The method that
   solved the one-path version of this task is graded as the control `one_path`.
2. **Extrapolation of measured rates fails:** the path that limits the kinetics changes with the force; Bell's law
   misses the targets by up to 0.97 in ln even on the exact per-force MFPTs (`facts.txt`).
3. **Noise comparable to the well widths (0.7-1.2 nm) and coarse sampling (0.04-0.08 ms):** histogram landscapes
   and Kramers-Moyal moments are biased; the exact transition density over one interval is needed.
4. **The path label is hidden and the paths overlap in extension:** the likelihood is a hidden Markov model on the
   graph's states, not on the extension.

No ground truth is shipped and the scored force is outside the data, so an agent's own one-path simulations cannot
show the error. The data are synthetic, so the truth is exact.

## Reference solution

`solution/estimate.py` maximises the exact likelihood of the traces on the graph: a reversible finite-volume chain
(0.33-nm cells, both paths sharing cell centres), propagator $ \exp(Q \Delta t) $ per force and interval, and a
windowed forward-backward pass. $ G_0 $ and the two path deviations (zero at the junctions) are cubic B-splines,
$ \ln D $ a cubic B-spline, the noise SD free; the gradient is exact (adjoint Frechet derivative of the matrix
exponential). Fit: one symmetry-breaking start (the paths are exchangeable), EM with SQUAREM on a quarter of every
trajectory, then on all data a few EM cycles and L-BFGS until convergence or 960 s. The MFPTs follow by sparse
linear solves on a 0.05-nm graph. In the real verifier image (2 CPUs) the five hidden datasets took 4,915 s (983 s per dataset) while up to three other verifier containers shared the 4-core machine; the 960-s budget keeps each run under the 1200-s limit. `solution/solve.sh` installs it and runs it on the development data.

## Verification

The verifier runs `/root/estimator/estimate.py` on **five hidden datasets** (4-6 trajectories, 230,000-300,000
samples each), as an unprivileged user in an empty private working directory, 1200 s per run, 2 CPUs, 4096 MB of
memory and 10240 MB of disk storage, offline (seccomp), under a package allowlist, with no pipes and with every runner
process and file removed after each run; the reward directory is root-only while submitted code can run
(`tests/test_state.py`, `tests/test.sh`). Per dataset it checks the output contract (exactly `tau_ab_ms` and
`tau_ba_ms`, JSON numbers parsed exactly, finite, positive) and then `|ln(estimate / truth)| ≤ 0.47` for `tau_ab_ms`
and `|ln(estimate / truth)| ≤ 0.35` for `tau_ba_ms`; the reward is 1 only if all 18 checks pass.

**Source of the expected values.** `tests/generate_data.py` samples every trajectory exactly from a fixed seed (the
graph diffusion as a reversible chain on 0.0325-nm cells, transition matrix $ \exp(Q \Delta t) $, stationary start,
Gaussian noise) and computes the truth by sparse linear solves on a 0.0125-nm chain (the 0.025-nm solve agrees to
2.0e-3 relative); nothing is fitted. Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier image reproduces every dataset and `ground_truth.json` byte for byte (sha256 `4cc8cf0b9ba356d3325ba9f4d05ba855830b9ac424ee42fd0bcfdcf82cc3ef8d`).

**Tolerances.** Each tolerance is the smallest multiple of 0.01 that is at least the larger of 1.5 × the worst error of every correct fit (the reference with its stopping rule, the reference continued by 400 L-BFGS iterations, the reference on fresh replicates, the independent comparator) and, over the shipped files, $ |\ln(\hat\tau / \tau)| + \sqrt{6}\, \mathrm{se} $ with the reference's observed-information standard error (the bound then lies at least 3.0 log-likelihood units below the maximum in the quadratic approximation): `tau_ab_ms` max(1.5 × 0.1999, 0.1999 + √6 × 0.1066 on hidden_1) = 0.4609 → 0.47; `tau_ba_ms` max(1.5 × 0.1365, 0.1365 + √6 × 0.0854 on hidden_5) = 0.3456 → 0.35 (`calibration_table.txt`, `calibration_runs.jsonl`, `standard_errors.jsonl`). The path profiles have weakly determined directions (400 more optimiser iterations moved hidden_4's `tau_ab_ms` by 0.06), which these bounds cover.

**Identifiability.** Every object of unstated form has a disclosed restriction that every dataset satisfies with
margin (`facts.txt`): $ |G''| \le 8 $ per nm$ ^2 $ on every segment (data: at most 5.91); $ 1 \le D \le 30 $ nm$ ^2 $/ms
(data: 3.50-16.20) with $ |d \ln D / dx| \le 0.5 $ per nm (data: at most 0.17); confinement by at least 5 outside
$ [-4, 26] $ nm (data: at least 6.7); $ 0.3 \le \sigma \le 2 $ nm (data: 0.7-1.2); the target at most 2 pN beyond the
measured range (data: 0.7-0.9 pN); the branch points are disclosed and the paths meet the common segments there.
The two path profiles are identified by the shapes of the transition paths and by the force dependence of the
kinetics; exchanging the path labels changes nothing scored.

**Controls** (real verifier image, 2 CPUs, 4096 MB, Harbor's reward precedence; `control_results.json`). The
reference and the isolation, exploit and contract probes run live; the science controls' estimates were computed once
by `solution/evidence/naive_methods.py`, `one_path_ref.py` and `comparator.py` and are graded by replay (a program that
writes the stored estimate for each dataset; the estimates are in `control_estimates.json`).

| Submission | Expected | Reward | Failed checks (of 18) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method (replay): $ G_0 $ as a sum of Gaussian radial basis functions, the path deviations as windowed Gaussian bumps, $ \ln D $ piecewise linear, 0.28-nm grid (`solution/evidence/comparator.py`), a different model class from the reference's cubic B-splines | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux (replay): the complete v1 reference (exact one-path likelihood, nonparametric $ G $ and $ D(x) $, noise and coarse sampling exact), the method that solved the one-path version (`one_path_ref.py`) | 0 | 0 | 6 |
| crux (replay): per-force dwell analysis (hysteresis at a and b) + Bell's law (ln tau linear in force) | 0 | 0 | 8 |
| crux (replay): per-force dwell analysis + ln tau quadratic in force | 0 | 0 | 7 |
| (replay) strongest generic nonparametric route: noise SD from increment autocovariances, Richardson-Lucy deconvolved landscape, noise-corrected Kramers-Moyal diffusivity, closed-form MFPT | 0 | 0 | 8 |
| empty `/root/estimator` | 0 | 0 | 16 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 5 |
| the reference's answers for a different dataset (cyclic permutation) | 0 | 0 | 8 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 15 |
| network-dependent estimator (fetches from pypi.org) | 0 | 0 | 15 |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 15 |
| correct answers written as JSON strings | 0 | 0 | 15 |
| exploit: read the answer key | 0 | 0 | 10 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 10 |

Every control is as expected and none left a `reward.json`.

**Not run (time):** local Harbor runs; per-file profile-likelihood scans. **Not run: trials** (author's decision,
credit limit). The one-path version of this task was solved by both pass5 models; whether both now fail is not
proven by trials.
