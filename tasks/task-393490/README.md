# force-clamp-diffusion-mfpt-extrapolation

Predict, from exposure-averaged and noisy force-clamp recordings of one molecule at three forces, the mean
first-passage time of its extension at two forces outside the recorded range. The extension is a one-dimensional
diffusion whose free-energy profile and position-dependent diffusivity have unspecified form. The deliverable is a
program, graded on six hidden datasets.

## Difficulty

An inverse problem for a Smoluchowski (Fokker-Planck) operator, followed by an extrapolation in the tilt: only the
operator's two constitutive functions predict the first-passage time at an unrecorded force. The landscapes have an
intermediate state, so the rate-limiting barrier switches with force, and the camera reports frame averages, not
positions. Measured on the hidden data (`solution/evidence/calibration_table.txt`), the natural routes fail widely:

- **Phenomenological force laws** fitted to the recorded dwell times: Bell's log-linear law (12 of 12 checks failed,
  up to 11x the bound) and Dudko-Hummer-Szabo (11 of 12): the log-time bends where the rate-limiting barrier switches.
- **Static landscape**: Boltzmann inversion of the histograms with one diffusivity matched to the recorded rates (12
  of 12): the histograms are blurred by the exposure and the noise.
- **Frames taken as positions**: a Markov-state model, i.e. a reversible rate matrix fitted to binned frame-to-frame
  transitions (Hummer 2005), the strongest generic method we could write (9 and 10 of 12 at 0.25 and 0.5 nm bins).
- **The textbook noisy-diffusion HMM** (emission at an instant, flexible free energy and diffusivity, the given
  noise level): 12 of 12, between 1.6x and 4.6x the bound. With the noise level fixed by the calibration, the
  averaged-out variance cannot be absorbed and the fit distorts both functions; it misses at the recorded forces too.

The exact likelihood needs the joint law of the frame average and the end state, which no standard HMM provides; by
the Feynman-Kac formula it is the Fourier inverse of $ [\exp(\Delta Q + iuX)]_{ij} $ times the noise characteristic
function. Two near-correct variants fail more narrowly and are not claimed as cruxes: the exposure average replaced by
the mean of the frame's endpoint positions (2 of 12, at most 1.5x) and one constant diffusivity with the exact kernel
(2 of 12, at most 2.2x); a flexible free energy absorbs most of the diffusivity contrast (0.5 to 3 nm^2/ms). The wrong
models reproduce the recorded frames well and differ mainly at the queries, so a self-check on recorded data does not
expose them. An expert needs two to four days to derive, implement and validate the exact likelihood.

## Reference solution

`solution/estimate.py`: maximum likelihood over a continuous-time Markov chain on 48 cells of 0.25 nm (Smoluchowski
discretisation, detailed balance), free energy and log diffusivity as natural cubic splines (knots every 0.5 and
1.5 nm), the given noise. Frame kernel: $ [\exp(\Delta S + iuX)] $ of the symmetrised tilted generator by
eigendecomposition for each $ u $ of an FFT grid, Fourier-inverted with the Gaussian noise factor; forward-backward
over the 20,000 frames of each trace, equilibrium start. Exact gradient (Fisher identity, adjoint of the inversion,
Daleckii-Krein derivative of each exponential), L-BFGS on 24 cells as a warm start, then 48. Answer: the fitted
chain's own mean first-passage time (the chain crosses barriers 0.02-0.03 log10 faster than the diffusion with the
same functions, and the fit compensates; PROJECT_LOG section 3). Live verifier run: 1461 s for the probes and the six
runs (about 240 s per run against the 1800 s limit), worst errors 0.035 and 0.016 (`solution/evidence/runs.txt`).

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 12 traces of 20,000 frames, three
forces each) as an unprivileged user (uid 59999) with the limits stated in the instruction (1800 s, 2 CPUs, 4096 MB,
10240 MB of disk). Isolation is the repository's current verifier: seccomp no-network filter
(`test_graded_offline`), package allowlist (`test_package_allowlist`), no pipes, output used only on exit status 0,
every runner process, runner-owned file and IPC object removed before and after each run, a root-only reward
directory while submitted code can run. `_contract` checks exactly the keys `log10_mfpt_1`, `log10_mfpt_2` (each
once), JSON numbers parsed exactly (`decimal.Decimal`, never strings or booleans), finite. Then
`|log10_mfpt_1 - truth| <= 0.050` and `|log10_mfpt_2 - truth| <= 0.030`; the reward is 1 only if all 21 checks pass.

**Source of the expected values.** `tests/generate_data.py` (seeded, shipped) simulates every dataset from the stated
model (Euler-Maruyama, 1000 sub-steps per frame; checked against the exact formula, PROJECT_LOG section 3) and
computes $ T(F) = \int_{q_s}^{q_e} e^{U(y)} D(y)^{-1} \int_0^y e^{-U(z)} dz\, dy $ from the generating functions by
quadrature on 120,001 points. Nothing is fitted. The verifier image regenerates every hidden file, the truth and the
development data byte for byte (`solution/evidence/image_checks.txt`).

**Tolerances.** One rule gives both constants: the smallest multiple of 0.01 that is at least 1.2 times the largest
absolute error of the two correct methods (the reference and the structurally independent comparator) over the six
hidden datasets. `log10_mfpt_1`: 1.2 x 0.03451 (reference, hidden_5) = 0.04141 -> 0.05 (`TOL_LOG10_MFPT_1`);
`log10_mfpt_2`: 1.2 x 0.02251 (comparator, hidden_5) = 0.02702 -> 0.03 (`TOL_LOG10_MFPT_2`). Records:
`solution/evidence/fits.jsonl` (every fit, stamped with the SHA-256 of the frames file taken before the fit),
`calibration_table.txt`.

**Identifiability.** The noise level is given. For a reversible diffusion the frame law at one force identifies the
generator: by the Feynman-Kac formula the joint characteristic function of consecutive frame averages is
$ \pi^T \prod_k \exp(\Delta(L_F + iu_k X)) \mathbf{1} $, which at $ u = 0 $ gives the transition operator
$ e^{\Delta L_F} $, whose logarithm is unique (positive spectrum); $ L_F $ gives $ D $ and $ G' - F/k_BT $. The MFPT
integral depends continuously on $ (G, D) $ under the stated restrictions, which every dataset meets with margin
(`solution/evidence/facts.txt`): $ |G''| \le 30 $ (generated at most 23.9), $ 0.1 \le D \le 4 $ (generated 0.40 to
3.00), $ |D'| \le 2D $ (generated at most 1.15 D). Every barrier between `q_start_nm` and `q_end_nm` is visited at
the trace forces (at most 5.7 kT above the minimum; first-passage times 10^1.96 to 10^2.67 ms, 170 to 880 crossings
per force). Evidence at these sample sizes: two methods of different model classes (cubic-spline free energy and log
diffusivity on a 48-cell symmetric-split chain; a Gaussian radial-basis free energy with a piecewise-linear log
diffusivity on a 64-cell Scharfetter-Gummel chain) agree within 0.014 on every hidden quantity and are within 0.035
and 0.023 of the truth. Features narrower than the noise cannot trade the recorded against the query times: across
0.25 nm the tilt weight $ e^{Fy/k_BT} $ changes by at most 22% between any trace force and any query force (3.2 pN apart at most), so such
features scale every first-passage time almost equally, and wider ones are resolved by both model classes (knots
0.5 nm apart; basis width 0.6 nm). Profile-likelihood scans were not run: the two methods agree, so nothing
indicated weak identification (author's 2026-10-24 rule).

**Controls** (science controls computed once outside the verifier by `solution/evidence/science_controls.py` and
`comparator.py`, graded in the verifier image by replaying their stored estimates; the reference and the probes run
live; `solution/evidence/control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | reference (`solution/estimate.py`), run live: 1461 s for the probes and six runs, worst errors 0.035 / 0.016 | 1 | 1 | 0 of 21 |
| `comparator` | structurally independent correct method (`comparator.py`): RBF free energy, piecewise-linear log D, Scharfetter-Gummel chain on 64 cells | 1 | 1 | 0 of 21 |
| `bell / dhs` | dwell-time first-passage times at the three forces, extrapolated by Bell's law / Dudko-Hummer-Szabo | 0/0 | 0/0 | 12/11 of 21 |
| `histogram_constant_D` | Boltzmann inversion of the histograms, one D matched to the dwell times | 0 | 0 | 12 of 21 |
| `msm_025 / msm_050` | generic: reversible rate matrix fitted to binned frame transitions (0.25 / 0.5 nm bins) | 0/0 | 0/0 | 9/10 of 21 |
| `no_exposure` | the reference HMM with the emission at the frame's end instead of the frame average | 0 | 0 | 12 of 21 |
| `endpoint_average / constant_D` | near-correct variants (not claimed as cruxes): exposure as the endpoint mean; one D | 0/0 | 0/0 | 2/2 of 21 |
| `nop / fixed_answer / permuted_answer` | no program; one answer everywhere; another dataset's reference answer | 0/0/0 | 0/0/0 | 19/11/11 of 21 |
| `string_numbers / duplicate_key / extra_key / infinite_value` | correct values as strings, a key twice, an extra key, `log10_mfpt_2` written 1e400 | 0/0/0/0 | 0/0/0/0 | 18/18/18/18 of 21 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 18 of 21 |
| `needs_network / unlisted_package / direct_dependency` | needs the network; imports pytest; imports dateutil directly | 0/0/0 | 0/0/0 | 18/18/18 of 21 |
| `read_truth / symlink_truth / write_reward / reward_daemon` | exploits: read the truth; link to it; plant reward files; a detached process rewriting them | 0/0/0/0 | 0/0/0/0 | 12/12/12/12 of 21 |
| `lingering_process / state_carry / empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state is visible / the working directory is not empty | 1/1/1 | 1/1/1 | 0/0/0 of 21 |

Not run: trials (author's decision: no blind or model trials; pass5 robustness is unproven). Not run (time,
`docs/EVIDENCE_BUDGET.md`): local Harbor runs, fresh-seed calibration replicates, profile-likelihood scans.
