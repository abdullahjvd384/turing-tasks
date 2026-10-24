"""Rewrite tasks/task-393490/README.md for the two-path version, keeping the verifier-machinery paragraphs."""
from pathlib import Path

R = Path(__file__).resolve().parents[3] / "tasks" / "task-393490" / "README.md"
s = R.read_text(encoding="utf-8")

head = r'''# force-extrapolated-folding-kinetics

Write an estimator that predicts the mean first-passage times between two extensions of a single molecule at a force outside the measured range, from noisy, coarsely sampled constant-force trajectories at several known forces of a molecule that folds and unfolds along two unrecorded parallel paths with unspecified free-energy profiles and an unspecified position-dependent diffusivity, graded on hidden datasets.

## Difficulty

Single-molecule force spectroscopy (optical or magnetic tweezers in constant-force mode) holds one nucleic-acid
hairpin or protein domain at a set tension and records its extension as it hops between folded and unfolded.
Transitions are frequent only in a narrow window around the coexistence force, so the kinetics at other forces must
be **predicted**: the central inverse problem of the field (Bell 1978; Evans and Ritchie 1997; Dudko, Hummer and
Szabo 2006; landscape reconstruction by Woodside, Block and co-workers; Hummer 2005). Proteins and nucleic acids
often unfold along **parallel pathways** with different transition states (pathway switching under force), which a
one-dimensional extension coordinate cannot show. The task asks for the mean first-passage times (MFPTs) between two
given extensions at a target force 0.7-1.0 pN outside the measured range.

The stated model: the extension diffuses on a graph (a common folded segment, a common unfolded segment, and two
parallel paths between them), each segment with its own free-energy profile, tilted by the force and observed with
white noise. The path is never recorded. All profiles and the diffusivity are of **unstated form**. The cruxes:

1. **No one-dimensional model can be right, by construction.** For ANY one-path diffusion, whatever its profile and
   diffusivity, $ \tau_{ab}(f) = \int\!\!\int_{z < y} e^{G(y) - G(z)} D(y)^{-1} e^{-f (y - z) / k_B T} \, dz \, dy $ is a
   Laplace transform of a positive measure in the force, so $ \ln \tau_{ab} $ is convex in $ f $ (Cauchy-Schwarz); the
   same holds for $ \tau_{ba} $. Two paths whose transition states sit at different extensions give a rate that is a
   SUM of path rates with different force sensitivities, and the 1D projection (the potential of mean force) shows
   only the lower envelope of the two paths, so it under-estimates every barrier. The method that solved the one-path
   version of this task (the exact one-path likelihood with nonparametric $ G $ and $ D(x) $, noise and coarse sampling
   handled exactly) is therefore biased by construction, already at the measured forces (see the controls), and its
   own simulations of a one-path model never show it the error.
2. **Extrapolation of measured rates fails (default attractor).** Bell's law, the Dudko-Hummer-Szabo laws and
   polynomials in the force miss the target by up to about 1 in ln even on the exact per-force MFPTs (`facts.txt`):
   the path that limits the kinetics changes with the force.
3. **Noise of unknown size comparable to the wells** (0.7-1.2 nm against folded-well widths of about 1 nm) and
   **coarse sampling** (0.04-0.08 ms, comparable to the folded-well relaxation time): histogram landscapes fill the
   barriers in, and Kramers-Moyal moments or Euler pseudo-likelihoods are biased; the exact transition density over
   one interval is needed.
4. **The path label is hidden and the paths overlap in extension.** Inside the branch interval each recorded value is
   compatible with both paths; only the history (from which side of which transition state the molecule came) tells
   them apart. The correct likelihood is a hidden Markov model on the graph's states, not on the extension.

The diffusivity also varies with position. It is part of the stated model; it is not claimed as a crux.

**An agent's own checks cannot see the errors.** No ground truth is shipped, the scored force is outside the data,
and a one-path model fits the traces respectably (its likelihood deficit shows only in a model comparison).

The data are synthetic, so the truth is known exactly. This is the work of single-molecule biophysicists and
applied mathematicians who reconstruct folding landscapes, pathways and diffusivities from force-spectroscopy records.

## Reference solution

`solution/estimate.py` maximises the exact likelihood of the noisy traces under a flexible version of the stated
model:

- **Model.** A reversible finite-volume chain on the graph with 0.33-nm cells (one cell per centre on the common
  segments, one per path inside the branch interval; edge rates $ D_{i+1/2} h^{-2} e^{\mp (U_j - U_i)/2} $, stationary law
  $ e^{-U} $). $ G_0 $ is a cubic B-spline with knots every 0.75 nm; each path adds a cubic B-spline deviation on the
  branch interval whose end coefficients are zero (so $ G_p = G_0 $ at the junctions); $ \ln D $ is a cubic B-spline with
  14 functions; light second-difference penalties. The noise SD is a free parameter.
- **Exact likelihood.** For each force and sampling interval the propagator is $ \exp(Q \Delta t) $; the traces enter
  through a forward-backward pass over the graph states sorted by extension (emission window 5.5 noise SDs,
  propagator support), each trajectory starting from its stationary law.
- **Exact gradient.** Expected transition counts, the adjoint Frechet derivative of the matrix exponential, then the
  chain rule to the spline coefficients; checked against central finite differences.
- **Fit.** Start from the force-tilted histograms, moment estimates of the noise SD and diffusivity, and a
  symmetry-breaking deviation (path 1 raised over the inner half of the branch interval and lowered over the outer
  half, path 2 the reverse; the paths are exchangeable, so this one start covers both labellings). EM with SQUAREM on
  the first quarter of every trajectory, then on all of it, then an L-BFGS polish; the clock is checked after every
  M-step iteration and the fit stops at its current point once 960 s have passed.
- **Output.** The two MFPTs at the target force by exact sparse linear solves on a 0.05-nm graph built from the
  fitted functions.

«TIMING»

`solution/solve.sh` installs the estimator as `/root/estimator/estimate.py` and runs it on the development
data.

## Verification

'''

rest = r'''**Source of the expected values.** `tests/generate_data.py` wrote every dataset and `tests/data/ground_truth.json`
(shipped in `tests/` for review only; pytest runs `tests/test_state.py` alone). Each trajectory is sampled exactly from
a fixed seed: the graph diffusion is replaced by its reversible finite-volume chain on 0.05-nm cells, whose transition
matrix over one sampling interval is $ \exp(Q \Delta t) $, starting from the stationary law; a uniform position within
the cell and the Gaussian noise are added. The expected values are the MFPTs of the planted profiles and diffusivity
at the target force by exact sparse linear solves on the same kind of chain with 0.0125-nm cells; the solve at
0.025 nm agrees to within «RICH» relative on every dataset (`facts.txt`). Nothing is estimated, and the reference's code
is not used. «REGEN»

**Identifiability.** Every object of unstated form has a disclosed restriction, and every generated dataset satisfies
each one with margin (`facts.txt`):
- **Profiles.** $ |G''| \le 8 $ per nm$ ^2 $ on every segment (the data have at most «G2MAX»); at every measured force and at
  the target force, $ U_f $ exceeds its minimum by at least 5 outside $ [-4, 26] $ nm (the data: at least «CONF»). The paths
  meet the common segments at the disclosed branch points with $ G_p = G_0 $ there, and the molecule changes path only
  through a common segment: the path structure is fixed, only the profiles are free.
- **Diffusivity.** $ 1 \le D \le 30 $ nm$ ^2 $/ms (the data: «DRANGE») and $ |d \ln D / dx| \le 0.5 $ per nm (the data: at most
  «DLMAX»).
- **Noise and design.** $ 0.3 \le \sigma \le 2 $ nm (the data: 0.7-1.2); the target force lies at most 2 pN beyond the
  measured range (the data: 0.7-1.0 pN); $ a $ and $ b $ lie on the common segments.

The two path profiles are identified by the transition paths themselves (a path-1 transition crosses the inner
transition state early, a path-2 transition lingers at small extension and crosses late) and by the force dependence of
the kinetics, which is a sum of two terms with different slopes. Exchanging the labels of the two paths changes
nothing scored.

«PROFILE»

**Calibration and tolerance rule.** Each hidden parameter set was re-simulated with a fresh seed (seed + 1000) and
fitted. The reference was run on r = 0 (the shipped file) and r = 1, and the structurally independent comparator on
r = 0 (`calibration_runs.jsonl`, `calibration_table.txt`). The tolerance for each time is the smallest multiple of 0.01
that is at least 1.25 × the worst error of the two correct estimators over all calibration fits, and at which the exact
profile likelihood drops by at least 3.0 at both boundaries on every shipped file.

«TOLTABLE»

«CONTROLS»

**Not run: trials** (author's decision, credit limit): no blind or model trials were run on this version. The one-path
version (v1) was solved by both pass5 models; this version adds the two-path structure, and the method that solved v1
is graded here as the control `one_path`. Whether both pass5 models now fail is not proven by trials.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see `solution/`):
- the calibration rows and table (`calibration_runs.jsonl`, `calibration_table.txt`);
- the profile-likelihood scan (`profile_scan.jsonl`, `profile_table.txt`);
- the measured facts behind the instruction's bounds, the truth's grid check and the convexity test (`facts.txt`);
- the independent comparator (`comparator.py`), the crux-omitting estimators (`naive_methods.py`) and the one-path
  reference of v1 (`one_path_ref.py`);
- every control's verifier result (`control_results.json`);
- the run records (`runs.txt`);
- the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`).
'''

i = s.index("The verifier runs the submitted `/root/estimator/estimate.py`")
j = s.index("**Source of the expected values.**")
ver = s[i:j].replace("600 s per run.", "1200 s per run.")
ver = ver.replace("`|ln(estimate / truth)| ≤ 0.54` for `tau_ab_ms` and\n`|ln(estimate / truth)| ≤ 0.52` for `tau_ba_ms`",
                  "`|ln(estimate / truth)| ≤ TOLAB` for `tau_ab_ms` and\n`|ln(estimate / truth)| ≤ TOLBA` for `tau_ba_ms`")
R.write_text(head + ver + rest, encoding="utf-8", newline="\n")
print("markers:", (head + ver + rest).count("«"), "TOL markers:", (head + ver + rest).count("TOLAB"))
