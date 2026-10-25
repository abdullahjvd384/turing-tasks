# overcomplete-mixing-identification-unknown-nongaussianity

Count the 5 or 6 independent non-Gaussian sources of a 5-sensor instantaneous linear mixture (laws of unknown form,
Gaussian noise of unknown covariance) and return every mixing direction; graded on six hidden datasets of 400,000
snapshots, four of them with more sources than sensors.

## Difficulty

Underdetermined blind identification is the problem of array processing with more emitters than antennas and of
EEG/MEG and vibration source separation (De Lathauwer & Castaing 2008; Comon & Rajih 2006). The mixing matrix is
identified up to order and sign for any number of sources, in Gaussian noise of any covariance (Eriksson & Koivunen
2004), but the familiar routes fail by construction (`solution/evidence/calibration_table.txt`):

- **The textbook overcomplete method is blind.** It decomposes the fourth-order cumulant tensor (FOOBI and relatives).
  Some sources have EXACTLY zero fourth cumulant: a symmetric two-point / Student-t mixture (nu in [4.5, 5.5]: third
  cumulant 0, sixth moment infinite, so no cumulant of order 3-6 sees it; its sample kurtosis even reads negative) and
  a skewed two-point law with $ p(1-p) = 1/6 $; impulsive sources (Bernoulli x Student t, nu in [6, 8]) make every
  sample fourth cumulant erratic. `cumulant4` and `cumulant34` fail 6 of 6 hidden sets (wrong count, or columns 65-79
  deg off); an agent's own simulator with Laplace, uniform or BPSK sources confirms such a method.
- **The working statistic is the second characteristic function at finite arguments:**
  $ H(u) - H(0) = \sum_i [g_i''(a_i^\top u) - g_i''(0)] a_i a_i^\top $ at every $ u $, so the noise drops out and every
  non-Gaussian source leaves a rank-one trace. Near the origin it reduces to the cumulants again (`chf_origin_*`).
- **More sources than sensors** on four sets: no whitening, FastICA or JADE; the columns are the rank-one elements of
  an r-dimensional subspace of 5 x 5 symmetric matrices (unique for $ r \le d(d-1)/2 = 10 $).
- **The count is part of the answer:** a missed or an invented component fails the dataset; every moment-method
  control fails here. Neither the calibrated rank test nor the reference's second stage is claimed as a crux: a fixed
  5% singular-value cut (`fixed_threshold`) and one stage (`single_stage`) also pass (positive variants below).

An expert needs two to four days to design, implement and tune the pipeline.

## Reference solution

`solution/estimate.py` (numpy): (1) empirical Hessians of $ \log E e^{i u^\top x} $ minus $ H(0) = -\mathrm{Cov}(x) $
at 600 points where the empirical characteristic function is not close to zero (24 block sums, one pass), each point
weighted by its own sampling noise (linearised random-sign replicates of the block deviations); (2) r by a projected
sequential test (the k-th direction counts if the stack's largest singular value, projected off the first k-1,
exceeds twice that of the noise replicates); (3) rank-one elements of the row space by power iterations from 800
starts; (4) alternating least squares; (5) three rounds of lines orthogonal to every four estimated columns (those
sources are silent there, so the others are probed at larger arguments), then re-test, re-extract, refine.
208-266 s per dataset on one core of a loaded laptop.

## Verification

The verifier runs `/root/mixing/identify.py` on six root-only hidden datasets as an unprivileged user (uid 59999) with
the stated limits (1800 s, 2 CPUs, 4096 MB, 10240 MB of disk), under the repository's current isolation: seccomp
no-network filter (`test_graded_offline`), package allowlist (`test_package_allowlist`), no pipes, output used only on
exit 0, every runner process, file and IPC object removed before and after each run, root-only reward directory.
`_contract` checks exactly the keys `num_sources` (a JSON integer in [5, 6]; numbers parsed with `decimal.Decimal`) and
`mixing_columns` (exactly that many arrays of five finite JSON numbers, norms in [0.999, 1.001]). Then `num_sources`
must equal r and a one-to-one matching must keep every line angle `arccos|a_hat . a| <= 2.5` degrees. Reward 1 only if
all 21 checks pass.

**Source of the expected values.** `tests/generate_data.py` (seeded, shipped) draws A, the sources (ten families) and
the noise; the truth is A itself. The verifier image regenerates every file byte for byte (`image_checks.txt`).

**Tolerance.** `TOL_ANGLE_DEG = 2.5` = the smallest 0.5-degree step >= 1.25 x the largest matched angle of either
correct method on the nine datasets and the ten class-edge sets = 1.25 x max(0.92, 0.81, 1.60, 1.71) = 2.13 -> 2.5
(reference and structurally independent comparator, exact count on 19 of 19). The comparator's worst, 1.71, is
<= 2.5 / 1.2 = 2.08. Every failing control fails the count or misses by tens of degrees.

**Identifiability.** With independent non-Gaussian sources and pairwise non-collinear columns, A is unique up to order
and sign for any r, in Gaussian noise of any covariance (Eriksson & Koivunen 2004). The instruction discloses what makes
it hold at n = 400,000: line angles >= 25 deg, r in {5, 6}, sd in [1.0, 1.25], finite fourth moment, noise eigenvalues
in [0.02, 0.15], and a non-Gaussianity floor where a mixture is observable,
$ \max_{|\theta| \le 1.5/\sigma} |E e^{i\theta s} - e^{-\sigma^2\theta^2/2}| \ge 0.06 $, which closes the attacks a
distribution-distance floor admits (a tiny or far atom; a Gaussian rounded to a lattice of spacing 1: Kolmogorov
distance 0.2, deviation 1e-5 on that band). Every generated source satisfies it (`solution/evidence/facts.txt`:
smallest deviation 0.118, smallest angle 25.86 deg). Weak identifiability seen twice in design (a light-tailed
zero-kurtosis law; 7 sources) narrowed the class; its edge (`stress_check.jsonl`: ten sets, up to three zero-kurtosis
sources at sd 1.0 and maximal blur, up to four BPSK, maximal noise) gives both correct methods the exact count on 10 of
10, the weakest source's rank-test ratio >= 4.32 against the threshold 2.0.

**Controls** (science controls computed once outside the verifier by `science_controls.py` and `comparator.py` through
`run_method.py`, graded in the verifier image by replaying their stored outputs; the reference and the probes run
live; `solution/evidence/control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | reference (`solution/estimate.py`), run live: 2335 s for the probes and six runs on a loaded laptop | 1 | 1 | 0 of 21 |
| `comparator` | structurally independent correct method (`comparator.py`): deterministic shell design, jackknife weights, random-matrix-edge count, algebraic rank-one detection (De Lathauwer), final ridge fit of the log-characteristic function itself | 1 | 1 | 0 of 21 |
| `cumulant4` | textbook overcomplete ICA: fourth-order cumulant tensor, same rank test, rank-one extraction | 0 | 0 | 14 of 21 |
| `cumulant34` | careful moment method: third- and fourth-order cumulant slices together | 0 | 0 | 13 of 21 |
| `chf_origin_90` / `chf_origin_75` | characteristic-function Hessians only where the modulus of phi is >= 0.90 / >= 0.75 (the small-argument, cumulant-like regime), one stage | 0 (each) | 0 (each) | 4 / 1 of 21 |
| `single_stage` / `fixed_threshold` | positive variants: the reference without its second-stage design; with r = number of singular values above 5% of the largest | 1 (each) | 1 (each) | 0 of 21 (each) |
| `nop` / `fixed_answer` / `permuted_answer` | no program; one answer everywhere; another dataset's reference answer | 0 (each) | 0 (each) | 19 / 8 / 8 of 21 |
| `string_count` / `float_count` / `duplicate_key` / `extra_key` / `string_entries` / `unnormalised` | `num_sources` as a string or as `6.0`; a key twice; an extra key; numbers as strings; columns of norm 2 | 0 (each) | 0 (each) | 18 of 21 (each) |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 18 of 21 |
| `needs_network` / `unlisted_package` / `direct_dependency` | needs the network; imports pytest; imports dateutil | 0 (each) | 0 (each) | 18 of 21 (each) |
| `read_truth` / `symlink_truth` / `write_reward` / `reward_daemon` | exploits: read the truth; link to it; plant reward files; a detached process rewriting them | 0 (each) | 0 (each) | 8 of 21 (each) |
| `lingering_process` / `state_carry` / `empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state is visible / the working directory is not empty | 1 (each) | 1 (each) | 0 of 21 (each) |

Not run: trials (author's decision: no blind or model trials; pass5 robustness is unproven). Not run (time,
`docs/EVIDENCE_BUDGET.md`): local Harbor runs, fresh-seed replicates of the hidden files.
