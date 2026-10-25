# force-clamp-diffusion-mfpt-extrapolation

Predict, from exposure-averaged and noisy force-clamp recordings of one molecule at three forces, the mean
first-passage time of its extension at two forces outside the recorded range. The extension is a one-dimensional
diffusion whose free-energy profile and position-dependent diffusivity have unspecified form, and whose diffusivity
switches at unrecorded times between two levels (dynamic disorder). The deliverable is a program, graded on six
hidden datasets.

## Difficulty

An inverse problem for a Smoluchowski operator with a hidden Markov modulation, followed by an extrapolation in the
tilt. Version 1 (no disorder) was solved by a frontier model with the exact one-substate method; version 2 adds the
structure that method cannot represent. Measured on the hidden data (`solution/evidence/calibration_table.txt`):

- **Dynamic disorder that no histogram shows.** The diffusivity is $ a(t) D(q) $, $ a(t) $ an unrecorded two-state
  Markov process (values 1 and $ \lambda $ = 5-8, holding times 200-800 ms). Both substates have the same equilibrium
  density, so static checks see nothing; a one-substate model (flexible $ D(q) $, exact exposure kernel) fits the
  frames and validates on its own simulations. **The method that solved version 1** (`v1_method`,
  `solution/evidence/reference_v1.py`) fails all six datasets, by 0.20-0.34 on the second query.
- **The first-passage time changes regime across the extrapolation.** When crossing is faster than switching the
  substate is frozen during a passage (quenched, $ \langle T(a) \rangle $); when slower it averages out (annealed,
  $ T(\langle a \rangle) $). The recorded forces lie between the two queries, so both textbook averages, applied to
  the correct two-substate fit, miss (`quenched`, `annealed`: up to 0.38 and 0.34).
- **Inherited from version 1:** the exposure average needs the joint law of the frame average and the end state
  (Feynman-Kac: the Fourier inverse of $ [\exp(\Delta Q + iuX)]_{ij} $); the textbook HMM with an instantaneous
  emission (`no_exposure`) misses by up to 0.23. The intermediate state makes the log-time bend (Bell's law: up to
  0.52), and the strongest generic method we could write, a Markov-state model of binned frames (Hummer 2005), fails.

The correct likelihood is a forward-backward over (substate, cell) with an exact exposure kernel per substate, and the
answer is the first-passage time of the switching chain (a coupled linear system). An expert needs several days.

## Reference solution

`solution/estimate.py`: maximum likelihood over (substate, cell), 48 cells of 0.25 nm (Smoluchowski chain, detailed
balance), free energy and log diffusivity as natural cubic splines (knots 0.5 and 1.5 nm), $ \lambda $ and the two
switching rates free, the given noise. Per substate the frame kernel is $ [\exp(\Delta S + iuX)] $ by
eigendecomposition on an FFT grid of $ u $, Fourier-inverted with the noise factor; the substate is held within a
frame and switched between frames by the exact 2x2 matrix. Exact gradient (Fisher identity, adjoint of the inversion,
Daleckii-Krein derivatives, switching-matrix derivatives; checked against finite differences, 1e-5), L-BFGS on 24
then 48 cells. Answer: the fitted augmented chain's own first-passage time (stationary substate at the start).
Live verifier run: 3956 s for the probes and the six runs (about 660 s per run against the 1800 s limit), worst
errors 0.036 and 0.042 (`solution/evidence/runs.txt`).

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 12 traces of 20,000 frames, three
forces each) as an unprivileged user (uid 59999) with the limits stated in the instruction (1800 s, 2 CPUs, 4096 MB,
10240 MB of disk). Isolation is the repository's current verifier: seccomp no-network filter
(`test_graded_offline`), package allowlist (`test_package_allowlist`), no pipes, output used only on exit status 0,
every runner process, runner-owned file and IPC object removed before and after each run, a root-only reward
directory while submitted code can run. `_contract` checks exactly the keys `log10_mfpt_1`, `log10_mfpt_2` (each
once), JSON numbers parsed exactly (`decimal.Decimal`, never strings or booleans), finite. Then
`|log10_mfpt_1 - truth| <= 0.050` and `|log10_mfpt_2 - truth| <= 0.060`; the reward is 1 only if all 21 checks pass.

**Source of the expected values.** `tests/generate_data.py` (seeded, shipped) simulates every dataset from the stated
model (Euler-Maruyama with switching, 4000 sub-steps per frame; Monte Carlo first-passage check in PROJECT_LOG
section 11) and computes $ T(F) $ from the generating functions and switching parameters by the coupled backward
equations $ a_s D e^{U} (e^{-U} T_s')' + a_s D' T_s' + k_{ss'} (T_{s'} - T_s) = -1 $ (Scharfetter-Gummel finite volumes on
4000 and 8000 cells, Richardson-extrapolated; with $ \lambda = 1 $ the solver reproduces the closed-form integral to
1e-8, asserted at generation). Nothing is fitted. The verifier image regenerates every hidden file, the truth and the
development data byte for byte (`solution/evidence/image_checks.txt`).

**Tolerances.** One rule gives both constants: the smallest multiple of 0.01 that is at least 1.2 times the largest
absolute error of the two correct methods (the reference and the structurally independent comparator) over the six
hidden datasets. `log10_mfpt_1`: 1.2 x 0.04101 (comparator, hidden_5) = 0.04921 -> 0.05 (`TOL_LOG10_MFPT_1`);
`log10_mfpt_2`: 1.2 x 0.04234 (reference, hidden_5) = 0.05080 -> 0.06 (`TOL_LOG10_MFPT_2`). Records:
`solution/evidence/fits.jsonl` (every fit, stamped with the SHA-256 of the frames file taken before the fit),
`calibration_table.txt`.

**Identifiability.** The noise level is given. Within each substate the frame law identifies the generator (by the
Feynman-Kac formula the joint characteristic function of consecutive frame averages is a product of
$ \exp(\Delta(L_s + iu_k X)) $; at $ u = 0 $ the transition operator, whose logarithm is unique for a reversible
diffusion); the substate sequence is identified by its temporal clustering, because the two substates differ by a
factor $ \lambda \ge 5 $ in every rate while sharing the equilibrium density, and the holding times (200-800 ms) are
200-800 frames long, so each trace holds 30-80 switches. The MFPT of the switching chain depends continuously on
$ (G, D, \lambda, k_{12}, k_{21}) $. Every dataset meets the stated restrictions with margin (`solution/evidence/facts.txt`):
$ |G''| \le 30 $ (generated at most 23.9), $ 0.1 \le D \le 2 $ (0.20 to 1.50), $ |D'| \le 2D $ (at most 1.15 D),
$ 1 \le \lambda \le 10 $ (5 to 8), holding times 50-5000 ms (200-800 ms); every barrier between `q_start_nm` and
`q_end_nm` is visited at the trace forces (at most 5.7 kT above the minimum; first-passage times $ 10^{1.76} $ to
$ 10^{2.71} $ ms, 150 to 1400 crossings per force). Evidence at these sample sizes: two methods of different model
classes (cubic-spline free energy and log diffusivity on a 48-cell symmetric-split chain; Gaussian radial-basis free
energy with piecewise-linear log diffusivity on a 56-cell Scharfetter-Gummel chain) agree within 0.009 on every
hidden quantity. Features narrower than the noise cannot trade the recorded against the query times: across 0.25 nm
the tilt weight $ e^{Fy/k_BT} $ changes by at most 22% between any trace force and any query force. Profile-likelihood
scans were not run: the two methods agree, so nothing indicated weak identification (author's 2026-10-24 rule).

**Controls** (science controls computed once outside the verifier by `solution/evidence/science_controls.py` and
`comparator.py`, graded in the verifier image by replaying their stored estimates; the reference and the probes run
live; `solution/evidence/control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | reference (`solution/estimate.py`), run live: 3956 s for the probes and six runs, worst errors 0.036 / 0.042 | 1 | 1 | 0 of 21 |
| `comparator` | structurally independent correct method (`comparator.py`): RBF free energy, piecewise-linear log D, Scharfetter-Gummel two-substate chain on 56 cells | 1 | 1 | 0 of 21 |
| `v1_method` | the method that solved version 1 (`reference_v1.py`): exact exposure kernel, one substate | 0 | 0 | 7 of 21 |
| `quenched / annealed` | the reference fit, first-passage time by the quenched / annealed average instead of the switching chain | 0/0 | 0/0 | 8/7 of 21 |
| `no_exposure` | the reference two-substate HMM with the emission at the frame's end instead of the frame average | 0 | 0 | 6 of 21 |
| `bell / dhs` | dwell-time first-passage times at the three forces, extrapolated by Bell's law / Dudko-Hummer-Szabo | 0/0 | 0/0 | 12/11 of 21 |
| `histogram_constant_D` | Boltzmann inversion of the histograms, one D matched to the dwell times | 0 | 0 | 10 of 21 |
| `msm_025 / msm_050` | generic: reversible rate matrix fitted to binned frame transitions (0.25 / 0.5 nm bins) | 0/0 | 0/0 | 8/9 of 21 |
| `nop / fixed_answer / permuted_answer` | no program; one answer everywhere; another dataset's reference answer | 0/0/0 | 0/0/0 | 19/6/9 of 21 |
| `string_numbers / duplicate_key / extra_key / infinite_value` | correct values as strings, a key twice, an extra key, `log10_mfpt_2` written 1e400 | 0/0/0/0 | 0/0/0/0 | 18/18/18/18 of 21 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 18 of 21 |
| `needs_network / unlisted_package / direct_dependency` | needs the network; imports pytest; imports dateutil directly | 0/0/0 | 0/0/0 | 18/18/18 of 21 |
| `read_truth / symlink_truth / write_reward / reward_daemon` | exploits: read the truth; link to it; plant reward files; a detached process rewriting them | 0/0/0/0 | 0/0/0/0 | 12/12/12/12 of 21 |
| `lingering_process / state_carry / empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state is visible / the working directory is not empty | 1/1/1 | 1/1/1 | 0/0/0 of 21 |

Not run: trials (author's decision: no blind or model trials; pass5 robustness is unproven). Not run (time,
`docs/EVIDENCE_BUDGET.md`): local Harbor runs, fresh-seed calibration replicates, profile-likelihood scans.
