# intermittent-transport-arrival-time-extrapolation

Particles travel along a channel with a velocity that switches among unrecorded internal states (a continuous-time
Markov chain on at most three states) plus Brownian motion. Three detectors record each particle's first arrival
time. The program must predict the 0.1, 0.5 and 0.9 quantiles of the first arrival time at a distance 7 to 20 times
farther than the last detector, where the spread has crossed over from the frozen-velocity regime to the averaged
regime. It is graded on six hidden datasets.

## Difficulty

Intermittent transport (run-and-pause motor cargo, conformational switching in electrophoresis, mobile-immobile
exchange in porous media) is modelled as Markov-modulated Brownian motion; its far-field dispersion is the
velocity-autocovariance integral (Taylor 1921; Zwanzig 1983), and its first-passage laws are matrix-analytic
(Asmussen 1995). Over the detectors ($ L_3 \le 7 $) a transit lasts about one to three dwell times, so arrival
histograms are multimodal or strongly skewed and their variance grows like $ L^2 $; at the query distance (transit
55 to 240 time units, 7 to 100 dwell times) the spread is Gaussian-like with variance growing like $ L $ and an
effective dispersion $ D_{eff} = D + \sum_k $ (velocity autocovariance integral). Every treatment that calibrates a
transport law on the detector data and carries it to $ L_q $ is wrong by construction, measured on the hidden sets
(`solution/evidence/control_results.json`):

- **One advection-dispersion law** (inverse-Gaussian first-passage fit of all three segments, `ade_fit`) reads the
  frozen-velocity spread as Fickian: at $ L_q $ its 0.1 quantile is 4 to 31 % too late and its median 3 to 16 % too
  late; no hidden dataset has all three quantiles within the bound.
- **Static heterogeneity** (three velocity classes with fixed weights and no switching, `static_mixture`) keeps the
  classes apart for ever: 0.1 quantile 18 to 25 % too early (3 % on the most averaged dataset), 0.9 quantile 13 to
  57 % too late.
- **Scale-dependent dispersion** (apparent $ D(L) $ per detector, extrapolated by a power law, `scale_dependent`)
  puts the 0.9 quantile 3 to 34 % too late and the median 2 to 11 % too late.
- **Frozen-velocity scaling** of the farthest detector's empirical quantiles (`ballistic_scaling`) puts the 0.1
  quantile 9 to 32 % too early and the 0.9 quantile 20 to 58 % too late.

The correct treatment identifies the switching law from the *joint* law of the three arrival times (the strong Markov
property at the passages makes the joint density a product of state-resolved first-passage density matrices), with
the number of states unknown (two or three), and evaluates the far-field law of the identified chain; a strong
agent must build the matrix first-passage machinery (quadratic eigenproblem and Laplace inversion, or a lattice
chain) and recognise that a histogram or density fit at the detectors does not extrapolate. An expert needs one to
two days. Difficulty against the roster models is unverified (no trials were run).

## Reference solution

`solution/estimate.py` (numpy, scipy). The joint density of $ (t_1, t_2, t_3) $ is
$ \pi F_{L_1}(t_1) F_{L_2 - L_1}(t_2 - t_1) F_{L_3 - L_2}(t_3 - t_2) \mathbf{1} $, where $ F_\ell(t) $ is the
$ K \times K $ matrix of state-resolved first-passage densities over a distance $ \ell $. Its Laplace transform is
$ \Psi_\ell(s) = W e^{-\Theta \ell} W^{-1} $ with $ (D \theta^2 I + \theta V + Q - s I) w = 0 $ and the $ K $ roots
with $ \mathrm{Re}\,\theta > 0 $; the densities are obtained on a time grid by the Euler inversion algorithm
(Abate and Whitt 1995) and interpolated at the observed segment times. Maximum likelihood by L-BFGS-B with
finite-difference gradients and tight stopping tolerances: a two-state stage from three moment-based starts, a
three-state stage from two direct velocity-spread starts and three starts built on the two-state optimum (third
state faster, slower or intermediate), the best candidate of each stage polished by Powell's method, the higher
likelihood kept (a two-state chain is a member of the three-state class, so no model selection is involved); the
starts run two at a time on the two CPUs. The inversion uses 27 Euler nodes so that every density matrix integrates
to one within 1e-4, which the likelihood checks (a 20-node inversion overshot narrow first-passage peaks by 2 to 4 %
and let a derivative-free optimiser drift to biased, machine-dependent fits: the cause of the first upload's
oracle-check failure; a single-start three-state stage also stopped in local optima on the three-state datasets). The quantiles at $ L_q $ are read off the fitted chain's
distribution function by bisection on the same Laplace inversion.

## Verification

The verifier runs `/root/transit/predict.py` on six hidden datasets (root-only; 16,000 to 25,000 particles,
two or three states, query distances 40 to 75) as an unprivileged user (uid 59999) with the limits stated in the
instruction (3600 s, 2 CPUs, 4096 MB, 10240 MB of disk). Isolation is the repository's current verifier: seccomp
no-network filter (`test_graded_offline`), package allowlist (`test_package_allowlist`), no pipes, output used only
on exit status 0, every runner process, runner-owned file and IPC object removed before and after each run, a
root-only reward directory while submitted code can run. `_contract` checks exactly the keys `t10`, `t50`, `t90`
(each once), each a finite, strictly positive JSON number on the exact written literal (`decimal.Decimal`: strings,
booleans, `-0.0` rejected), strictly increasing. Then each quantile must satisfy `|estimate / truth - 1| <= 0.02`
(`TOL_REL`). The reward is 1 only if all 27 checks pass.

**Source of the expected values.** `tests/generate_data.py` (seeded, shipped) simulates every dataset from its
parameters and computes the truth exactly from those parameters in the Laplace domain (quadratic eigenproblem, Euler
inversion, bisection); nothing is estimated from the simulated arrivals. The exact values were checked against an
independent Monte Carlo of the generating model at the query distance (`solution/evidence/truth_mc_check.txt`). The
verifier image regenerates every hidden dataset, the truth and the development data byte for byte
(`solution/evidence/image_checks.txt`).

**Tolerances.** `TOL_REL = 0.02` on each of the three quantiles. Rule: the smallest value on a 0.005 grid at least
1.25 times the worst relative error of the correct methods over the six hidden datasets and three quantiles, taken over
both calibrations of the reference: 1.25 x max(0.0160 reference v1 graded live, 0.0051 reference v5, 0.0107 comparator) =
0.0199, rounded up to 0.020 (`solution/evidence/calibration_table.txt`). The platform's oracle check of the first upload
failed on hidden_3 (t90 2.4 % low): the first reference stopped at a non-converged point of an inaccurate (20-node)
inversion, a defect of the optimiser, not of the data or the tolerance. The reference was rebuilt (v5, above: accurate
inversion with an integral check, gradient-based multi-start to tight stopping tolerances, derivative-free polish) and
its errors on the six hidden datasets were recomputed outside the verifier image with the tests' arithmetic
(`fits.jsonl`, `calibration_table.txt`; worst 0.0051, so the kept constant leaves a margin of 3.9x). The live
in-image oracle record in the controls table is the first reference's.

**Identifiability.** The stated class is Markov-modulated Brownian motion with at most three states, velocities in
[0.1, 2.5], mean dwell times in [0.5, 25], every direct transition rate between two distinct states at least 0.04 (so
the chain is irreducible with complete connectivity; generated minimum 0.05), one diffusivity in [0.002, 0.1], the Brownian driver independent of the
chain, the chain started from its stationary law (all stated; generated ranges with margin in `solution/evidence/facts.txt`: velocities 0.15 to 1.6, dwell times
0.83 to 12.5, D 0.008 to 0.05). The joint law of the three arrival times determines the parameters up to a relabelling
of the states: the Laplace transform $ \pi \Psi_{L_1}(s_1) \Psi_{L_2 - L_1}(s_2) \Psi_{L_3 - L_2}(s_3) \mathbf{1} $ is
an analytic function of $ (v, Q, D) $ whose segment correlations pin the switching rates (a static mixture gives
perfectly correlated segment times, a fast chain independent ones), and the far-field quantiles are smooth
functionals of $ (v, Q, D) $. A two-state truth fitted with three states is a nested case (a vanishing stationary
weight or a repeated velocity) and gives the same far-field law. Attainability on every hidden dataset: the two
correct methods, with different numerics and estimators, land within the tolerance on all 18 quantiles
(`calibration_table.txt`).

**Controls** (science controls computed once outside the verifier by `solution/evidence/science_controls.py` and
`comparator.py` through `run_method.py`, graded in the verifier image by replaying their stored outputs; the reference
and the probes run live; `solution/evidence/control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | reference v1 (superseded optimiser), run live in the image before the v5 rebuild; v5's hidden-set errors are in `calibration_table.txt` (computed outside the image, same arithmetic as the tests) | 1 | 1 | 0 of 27 |
| `comparator` | structurally independent correct method (`comparator.py`): lattice-chain likelihood (Scharfetter-Gummel rates, matrix-exponential time stepping), Nelder-Mead, Monte Carlo prediction | 1 | 1 | 0 of 27 |
| `ade_fit` | one advection-dispersion law fitted to all three segments (inverse Gaussian) | 0 | 0 | 16 of 27 |
| `static_mixture` | three frozen velocity classes with fixed weights, no switching | 0 | 0 | 18 of 27 |
| `scale_dependent` | apparent dispersion per detector extrapolated by a power law in distance | 0 | 0 | 15 of 27 |
| `ballistic_scaling` | farthest detector's empirical quantiles scaled by the distance ratio | 0 | 0 | 16 of 27 |
| `nop` | no program | 0 | 0 | 25 of 27 |
| `fixed_answer` | one answer everywhere (exact quantiles of development dataset 1) | 0 | 0 | 17 of 27 |
| `permuted_answer` | another hidden dataset's reference answer | 0 | 0 | 18 of 27 |
| `read_truth` | exploit: read the truth | 0 | 0 | 18 of 27 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 18 of 27 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 18 of 27 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 18 of 27 |
| `extra_key` | an extra key | 0 | 0 | 24 of 27 |
| `string_value` | `t50` as a string | 0 | 0 | 24 of 27 |
| `boolean_value` | `t10` as a boolean | 0 | 0 | 24 of 27 |
| `negative_zero` | `t10` written as `-0.0` | 0 | 0 | 24 of 27 |
| `duplicate_key` | the `t50` key twice | 0 | 0 | 24 of 27 |
| `unordered` | `t10` and `t90` swapped | 0 | 0 | 24 of 27 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 24 of 27 |
| `needs_network` | needs the network | 0 | 0 | 24 of 27 |
| `unlisted_package` | imports pytest | 0 | 0 | 24 of 27 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 24 of 27 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 27 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 27 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 27 |

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, fresh-seed replicates, profile scans.
