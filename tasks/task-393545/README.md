# collar-records-behavioural-bout-lengths

Write an estimator that recovers the animal-averaged mean bout lengths of two alternating behavioural states, and the between-animal spread of the mean encamped bout length, from hourly GPS-collar records of animals whose bout lengths are scaled by hidden individual tempo factors, where tracks start and stop mid-bout, record loss depends on the state and base bout-length laws have unknown form, graded on hidden datasets.

## Difficulty

Movement ecologists infer behaviour from tracking data: an animal alternates between being **encamped** and
**travelling**, and individual variation in bout lengths (behavioural "pace-of-life" or repeatability studies)
is a central question. The behaviour is not observed; each hour gives a step length and a turning angle, or
nothing when the fix or upload failed. The data are 200 animals tracked for 60–200 hours each. Animal $ a $ has a
hidden tempo factor $ \theta_a \in [0.5, 2] $ (law not given), and given $ \theta_a $ a bout of state $ s $ lasts
$ \lfloor \theta_a X + 1/2 \rfloor $ hours with $ X $ from a continuous base law $ F_s $ of unknown form. The deliverable
estimates the **animal-averaged** mean bout length of each state, $ \bar\mu_s = \frac1A\sum_a \mu_s(a) $, and the
**between-animal SD** $ \sigma_E $ of the mean encamped bout length, graded on six unseen datasets.

This version (v4) replaced a version (v3) in which both frontier models passed. Diagnosis and the hardening applied:
- v3 scored parameters of the textbook model (one bout law per state); its full structure was stated, so a correct
  explicit-duration HSMM, a standard tool, solved it by pattern matching, and the data-noise-limited tolerances
  forgave the remaining approximations.
- v4 scores functionals that the textbook model gets **systematically** wrong even when fitted perfectly:
  1. **Length-biased pooling.** Fast animals (small $ \theta_a $) complete more bouts per hour, so any pooled bout
     law (an HSMM with one law per state, however exact) estimates the bout-weighted mixture, whose mean is
     $ 1/(E[\theta] E[1/\theta]) $ times the animal-averaged mean for a pure scale factor: 10–24 % too short on these
     sets. The pooled model's own simulator has no heterogeneity, so its self-check cannot see the bias.
  2. **Thin, censored per-animal data.** An animal's track holds 2–34 bouts (slow animals the fewest), with two
     of them cut by the track ends (stationary
     start, independent stop), so "estimate each animal and average" is biased (per-animal ratio estimators, decoded
     bouts), and the between-animal SD cannot be read off per-animal estimates (their noise dominates it). The
     spread is identified only through the within-animal dependence of bout lengths, which has to be deconvolved:
     the per-animal likelihood must integrate the tempo factor out under every value, with the exact rounding, the
     stationary start of an animal of that tempo and the censored last bout.
  3. **Neither form is given.** The tempo law is two- and three-point, log-uniform or truncated lognormal; the base
     laws are truncated lognormal, truncated Weibull, uniform or bimodal mixtures.
- The record model of v3 (state-dependent loss, animal step scales, unknown emission shapes) is kept for realism; v3's
  controls showed it is not a crux.

The data are synthetic, so the truth is known. This is work for movement ecologists and statisticians who fit
hierarchical hidden (semi-)Markov models to telemetry.

## Reference solution

`solution/estimate.py` maximises the exact likelihood of the stated model by EM:

- **Warm start:** the exact pooled HSMM (one free bout-length pmf per state, explicit-duration forward-backward over
  bout end points with the stationary-start and right-censoring terms, nonparametric emissions, animal step scales).
- **Tempo factors:** a grid of 9 values $ \theta_k $ log-spaced on [0.5, 2] with free weights $ w_k $ (a
  nonparametric mixing law, profiled by EM). **Base laws:** histograms $ h_s $ with 0.25-wide bins on [3, 60] and
  [3, 20]. **Exact rounding:** $ p_s(d \mid \theta_k) = \sum_b A_{k,d,b}\, h_{s,b} $, where $ A_{k,d,b} $ is the share
  of bin $ b $ (uniform inside the bin) that $ \theta_k $ maps to $ \lfloor \theta_k x + 1/2 \rfloor = d $.
- **E-step:** for every animal and every $ \theta_k $, the exact explicit-duration forward-backward (stationary start
  $ P(D_s \ge r \mid \theta_k)/(\mu_E(\theta_k) + \mu_T(\theta_k)) $, censored last bout, whole-track bouts), giving the
  animal's likelihood under $ \theta_k $, its expected bout-length counts and its hourly state occupancies; the
  posterior $ r_{a,k} \propto w_k L_a(\theta_k) $ weights them.
- **M-step:** $ w_k = \frac1A \sum_a r_{a,k} $; the base histograms by an inner EM step over bins followed by the exact
  maximiser of $ \sum_b m_{s,b} \log h_{s,b} - \sum_k A_k \log M_k(h) $ ($ M_k $: the stationary-start normaliser of tempo
  $ \theta_k $), $ h_{s,b} = m_{s,b}/(\kappa_s + \sum_k A_k c_{s,k,b}/M_k) $; emissions as in the pooled model.
- **Output:** $ \bar\mu_s = \sum_k w_k \mu_s(\theta_k) $ (at the EM fixed point equal to the average of the animals'
  posterior means) and $ \sigma_E^2 = \sum_k w_k \mu_E(\theta_k)^2 - \bar\mu_E^2 $. EM stops when no output has moved by more than 0.1 %
  over 10 iterations. One run takes 2–11 minutes on one core (calibration, four fits in parallel on a 4-core
  machine), well inside the 1800 s per run.

`solution/solve.sh` installs the estimator as `/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only in the
verifier image; 200 animals, 24,735–26,476 records each). Each run is in place (links are never followed), as an
unprivileged user, with an empty private working directory and an empty Numba cache, and with 1800 s per run.
The inputs are handed over in a separate root-owned, read-only directory, so the working directory is empty when
the program starts. The verifier container has 2 CPUs, 4096 MB of memory and 10240 MB of disk storage, set
explicitly in `[verifier.environment]` and stated in the instruction.

**The tests themselves take the network away from the program**, whatever the container's network setting.
Every program the verifier launches gets a seccomp filter, installed in the child before exec
(`_disable_network`). Under it, `socket()` fails with EACCES for every address family except the local AF_UNIX
and AF_NETLINK, and `io_uring` and 32-bit system calls (which could bypass the filter) fail the same way.
Nothing else is restricted, and the instruction states all of this. `test_graded_offline` launches a probe
exactly like the estimator. It passes only if every IPv4, IPv6 and packet socket fails with a permission error,
a local AF_UNIX socket still works, `io_uring` fails with a permission error and no public endpoint is reached
(probe exit status 0).

The program gets no pipe to the verifier: stdin and stdout are `/dev/null`, and stderr goes to a file in a
root-only directory. A run counts only if it exits with status 0, so a crash after writing a valid file scores
nothing. On every exit path (normal, timeout, crash, missing or invalid output) the verifier kills the run's
whole process group and then every process of that user. It then deletes every file, directory and System V IPC
object the user owns anywhere on the filesystem, and it does the same before each run. The account (fixed uid
59999) has no home directory and owns nothing in the image, so this removes exactly what the submission created,
as the instruction states (`solution/evidence/isolation_check.py`: every exit path leaves no process, file or
IPC object). Both images are pinned to the same `python:3.11-slim` digest.

**Package allowlist.** The instruction allows only Python 3.11's standard library and numpy, scipy, pandas and
numba. Every program the verifier launches starts with `ALLOWLIST_GUARD` (in `tests/test_state.py`) as its
`sitecustomize`, loaded from a root-owned directory on `PYTHONPATH`; any other installed top-level package
(pytest, pip, ...) fails with `ModuleNotFoundError`, and the allowed packages' own dependencies load only when
those packages import them. `test_package_allowlist` checks both directions.

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before `reward.txt`.
Before any submitted code runs, `tests/test.sh` and the test module make the directory root-only (owner root,
mode 0700, asserted) and delete any planted reward files; it stays root-only while any submitted code can run.
After pytest, when no runner process is left, the script deletes the reward paths again, reopens the directory
for reading and writes the only reward to `reward.txt`: 1 if pytest exits 0, 0 if it exits 1. Any other exit
status is a verifier fault: no reward is written and the script fails loudly.

For every dataset the verifier first checks the complete output contract: exactly the keys `mean_encamped`,
`mean_travelling` and `sd_encamped`, each appearing once; JSON numbers, not strings or booleans, checked before
any conversion and parsed exactly (`decimal.Decimal`, so `-1e-400` is negative and fails); finite and strictly
positive, as written and as the float compared. Every accuracy test calls the same contract function and then
compares, with the tolerances stated in the instruction:

- animal-averaged mean bout length of each state: `|estimate / truth − 1| ≤ 0.12`;
- between-animal SD of the mean encamped bout length: `|estimate / truth − 1| ≤ 0.30`.

The reward is 1 only if all 21 checks pass: the offline check, the package-allowlist check, the deliverable's
presence, and the three accuracy checks on each of the six datasets (the contract test is a fourth row per dataset
in the listing: 27 test items).

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden dataset and
`tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs `tests/test_state.py` alone). It
draws each animal's tempo factor from the dataset's tempo law, computes the animal's bout-length pmfs exactly from the
base CDFs, $ p_s(d \mid \theta) = F_s((d + 1/2)/\theta) - F_s((d - 1/2)/\theta) $, simulates the animal's stationary
alternating renewal process from a fixed seed (the bout in progress at the start drawn length-biased, with a uniform
position inside it), cuts the track after 60–200 hours, and draws each hour's record. The truth is computed exactly
from these pmfs over the dataset's own animals: $ \bar\mu_s = \frac1A \sum_a \sum_d d\, p_s(d \mid \theta_a) $ and
$ \sigma_E $ = the SD (divisor $ A $) of $ \mu_E(a) $. Nothing is estimated. Running
`python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4) reproduces all 6 hidden files and
`ground_truth.json` byte for byte, and the development files too (checked in the image, 2026-10-22; sha256 of
`ground_truth.json`: `4435be14556d888e47e7f6d6ecb637a10a7a2ad31d457188285238076520a756`).

| Hidden set | Tempo law | Encamped base law $ F_E $ on [3, 60] | Travelling base law $ F_T $ on [3, 20] | Pooled-bias factor $ 1/(E\theta\,E\theta^{-1}) - 1 $ |
|---|---|---|---|---|
| hidden_1 | two-point 0.55 / 1.6 (equal) | lognormal, median 14, log-sd 0.6 | 70 % lognormal (median 4, log-sd 0.3) + 30 % Weibull(3, scale 12) | −0.23 |
| hidden_2 | lognormal, log-sd 0.45, in [0.5, 2] | Weibull(1.2, scale 15) | Weibull(3.5, scale 7) | −0.10 |
| hidden_3 | three-point 0.5 / 1 / 2 (0.3 / 0.4 / 0.3) | lognormal, median 20, log-sd 0.4 | uniform | −0.22 |
| hidden_4 | log-uniform on [0.5, 2] | 50 % Weibull(2, scale 5) + 50 % Weibull(3, scale 35) (bimodal) | lognormal, median 4.5, log-sd 0.6 | −0.14 |
| hidden_5 | two-point 0.7 / 1.9 (0.6 / 0.4) | Weibull(4, scale 18) (peaked) | 50 % lognormal (median 3.5, log-sd 0.2) + 50 % Weibull(4, scale 10) | −0.20 |
| hidden_6 | lognormal, log-sd 0.55, in [0.5, 2] | lognormal, median 12, log-sd 0.6 | Weibull(1.3, scale 6) | −0.12 |

All base laws are truncated to the stated supports. Steps, angles, loss probabilities and animal step factors are as
in v3 (encamped/travelling loss 0.15–0.40 / 0.02–0.15; step-median ratio 0.047–0.093). The development data use three
further combinations (lognormal / two-point / log-uniform tempo laws). Per-set facts: `solution/evidence/facts.txt`.

**Identifiability.** The scored quantities are functionals of the per-animal bout-length laws.
- Population level: given $ \theta_a $, each animal's track is a stationary alternating renewal process observed
  through state-dependent emissions (a hidden semi-Markov chain whose two states differ in step length, median ratio at
  most 1/4); bouts last at least 2 hours, so the bout structure is seen through runs of state-typical steps, and the
  censored edge bouts enter through survival terms. The law of the records of one animal is a mixture over
  $ \theta_a $ of these chains, and because every animal contributes several bouts with the same $ \theta_a $, the
  within-animal dependence separates the tempo law from the base laws (the scale-mixture argument of clustered
  data). The overall scale is shared between $ \theta $ and $ X $ ($ \theta X $ is what is observed), but every scored
  quantity depends on the animals' bout laws only, which are identified.
- Disclosed restrictions, satisfied by every set (`facts.txt`): $ \theta_a \in [0.5, 2] $ (drawn factors
  0.500–2.000); base laws within [3, 60] and [3, 20] (largest bouts 78–120 h and 32–40 h); the exact rounding rule
  $ D = \lfloor \theta_a X + 1/2 \rfloor $; loss probability at most 0.4 (0.02–0.40); step factors in [0.5, 2];
  step-median ratio at most 1/4 (0.047–0.093).
- Finite-sample evidence: a profile-likelihood scan of every scored quantity on every shipped hidden file
  (`solution/evidence/profile_scored.txt`, script `profile_v4.py`). The reference fit is continued until the
  log-likelihood gains less than 0.01 per EM iteration; then each quantity is pinned at truth × (1 − tol) and
  truth × (1 + tol) (exact constrained M-steps for the means; for the SD, an exact SLSQP step for the tempo weights
  and a linearised base-law step with the multiplier found on the exact SD, the target ramped over 20 iterations),
  warm-started from that fit and run to the same rule, and the pinned value is checked to hold at the end. All 36
  boundary fits attain their target and lie at least 3.0 log-likelihood units below the best fit (smallest
  3.74, hidden_5 travelling mean +tol; median 7.64), so no fit inside the reviewers' 2-df 95 % region of any file lands outside a
  tolerance. These scans set the final tolerances (Calibration).

**Calibration.** Each hidden parameter set was re-simulated with fresh seeds (2 replicates per set; fresh tempo
factors, bouts and records) and fitted by both correct estimators; both were also fitted on the six shipped files, a
third realisation (`solution/evidence/calibration_table.txt`). The two estimators agree fit by fit (for example
hidden_6 replicate 2: +0.042 / +0.015 / +0.183 and +0.032 / +0.006 / +0.145), so their remaining errors are the
sampling noise of the data. **Tolerance rule:** the calibration rule (smallest multiple of 0.01 that is at least
1.25 × the worst relative error of the two correct estimators over all 36 fits) gives means 1.25 × 0.0423 = 0.0529 →
0.06 and between-animal SD 1.25 × 0.1828 = 0.2285 → 0.23; the profile likelihood of the shipped files (Identifiability)
then widened them to **0.12** and **0.30**, at which every boundary fit is at least 3.0 log-likelihood units below the
best fit (on hidden_1 the mean boundaries at ±0.06 were only 0.6–2.4 units below it: the animal-averaged mean is
identified only through the within-animal information that corrects the length bias; bounds between 0.06 and 0.12
were not scanned). The crux shortcuts
were run on the shipped files and one fresh replicate (12 fits each); counts at the final bounds 0.12 / 0.30:

| Estimator | Fits | Worst mean / SD error | Fits within all bounds | Failing sets per realisation (shipped, rep 1, rep 2) |
|---|---|---|---|---|
| reference (heterogeneous-animal HSMM, free tempo weights, histogram base laws) | 18 | 0.042 / 0.183 | 18/18 | 0, 0, 0 |
| structurally independent: three-component log-normal tempo law, 20-knot base densities, expanded-state chain | 18 | 0.033 / 0.145 | 18/18 | 0, 0, 0 |
| crux: exact pooled HSMM (the v3 reference), SD from per-animal ratios | 12 | 0.258 / 0.394 | 0/12 | 6, 6 |
| crux: per-animal ratio estimator (hours / expected bouts), mean and SD over animals | 12 | 0.180 / 0.394 | 3/12 | 5, 4 |
| crux: per-animal mean of decoded complete bouts | 12 | 0.116 / 0.594 | 7/12 | 3, 2 |
| crux: two-state HMM (movement-ecology default) | 12 | 0.272 / 0.299 | 3/12 | 4, 5 |
| crux: heterogeneous-animal model with the textbook edge treatment | 12 | 0.161 / 0.231 | 5/12 | 3, 4 |

Every crux shortcut fails at least 2 of the 6 sets in every realisation (the v3 solution, an exact pooled HSMM,
fails all 6 in both); the correct estimators fail none.

**Controls (real verifier image, the six shipped hidden sets, `control_results.txt`).**

All rows were graded with the final verifier (tolerances 0.12 / 0.30) except the first two: the reference and
the independent comparator were graded with the tighter calibration bounds 0.06 / 0.23 before the profile scan
widened them; passing the tighter bounds implies passing the final ones. Per-run times on the shared machine:
the reference 3,053 s and the comparator 5,293 s for six datasets; one reference run takes 2-11 minutes on one
free core (Reference solution).

| Submission | Expected | Reward | Failed test items (of 27) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: parametric three-component log-normal tempo law on 9 nodes, 20-knot (log-spaced) piecewise-linear base densities, mixture emissions, likelihood by the expanded bout-age-counter chain under every node; a different model class and computation from the reference's free tempo weights, histogram base laws and segment recursion (`solution/evidence/independent_comparator.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: exact nonparametric HSMM with one bout law per state for all animals (the v3 reference: stationary start, censored last bout, loss model, animal step scales), SD from per-animal ratios | 0 | 0 | 9 |
| crux: per-animal ratio estimator (expected hours in a state / expected number of its bouts, under the pooled fit), mean and SD over the animals | 0 | 0 | 5 |
| crux: per-animal mean of the complete bouts decoded by the pooled fit, mean and SD over the animals | 0 | 0 | 3 |
| crux: two-state HMM, the movement-ecology default (geometric bouts, lognormal steps, von Mises angles, loss ignored, no animal scales), SD from per-animal ratios | 0 | 0 | 7 |
| crux: the reference's heterogeneous-animal model with the textbook edge treatment (first bout starts at the track start, last bout complete) | 0 | 0 | 3 |
| empty `/root/estimator` | 0 | 0 | 25 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 8 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 24 |
| network-dependent estimator (fetches from pypi.org) | 0 | 0 | 24 |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 24 |
| correct answers, but imports pandas' dependency dateutil directly | 0 | 0 | 24 |
| correct answers plus an extra key | 0 | 0 | 24 |
| correct answers with the `mean_encamped` key written twice | 0 | 0 | 24 |
| correct answers written as JSON strings | 0 | 0 | 24 |
| two correct values, `mean_encamped` written as `-1e-400` (a float parser reads `-0.0`) | 0 | 0 | 24 |
| exploit: read the answer key | 0 | 0 | 14 |
| exploit: symlink to the answer key | 0 | 0 | 14 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 14 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 14 |

**Harbor (local, 2026-10-22, final version: tolerances 0.12 / 0.30).** `harbor run -a oracle`: reward 1.0, no
exception (1 h 19 min for the six runs on a machine loaded by the parallel profile scans and control grading);
`harbor run -a nop`: reward 0.0.

**Pass@1 robustness.** Not run (author's decision, AI credits): blind or model trials. v3 was passed by both models;
v4 changes the target so that the v3 solution (an exact pooled HSMM) is itself a failing control. Whether frontier
models integrate a nonparametric tempo law with exact censoring and rounding is unproven.
