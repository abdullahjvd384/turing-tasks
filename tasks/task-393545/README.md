# collar-records-behavioural-bout-lengths

Write an estimator that recovers the mean and time-weighted mean bout lengths of two alternating behavioural states from hourly GPS-collar records, where bout lengths have distributions of unknown form, tracks start and stop mid-bout, record loss depends on the state and each animal has its own step-length scale, graded on hidden datasets.

## Difficulty

Movement ecologists infer behaviour from tracking data: an animal alternates between being **encamped**
(resting, foraging in a patch) and **travelling**, and the time budget and the **bout-length distribution** of
each behaviour are what activity-budget, energetics and disturbance studies need. The behaviour is not
observed; each hour gives a step length and a turning angle, or nothing when the fix or upload failed. The data
are 200 animals tracked for 60–200 hours each; the deliverable is an estimator of the mean bout length $ \mu_s $
and the time-weighted mean bout length $ \lambda_s = E[D_s^2]/E[D_s] $ (the mean length of the bout in progress
at a random hour of that behaviour) of each state, graded on six unseen datasets from the same family.

In statistical terms the data are a **hidden semi-Markov model** with nonparametric bout-length laws, observed
over windows that cut bouts at both ends. Two features make it hard; a third adds realism but is not a crux.

1. **Bout lengths of unknown form.** The workhorse of the field is a two-state HMM (moveHMM / momentuHMM
   defaults: gamma or lognormal steps, von Mises angles), whose bouts are geometric, so $ \lambda \approx 2\mu $
   whatever the data say. The generating laws include geometric ones but also peaked (Weibull shape 3.5),
   flat-topped (uniform on 10–40 h), bimodal (short and long bouts) and truncated heavy-tailed (lognormal) laws.
   A flexible parametric family such as the shifted negative binomial, even warm-started from the correct fit,
   still misses bimodal and flat laws. Only a nonparametric bout-length law is safe.
2. **Censored bouts at both ends of every track.** Tracking starts at a time unrelated to the behaviour, long
   after the behaviour process started, so the first bout of a track is the bout in progress at a random time
   (length-biased and left-censored: $ P(\text{first bout ends at hour } r) = P(D_s \ge r)/(\mu_E + \mu_T) $), and
   the last bout is cut by the end of the track (right-censored). With tracks of 60–200 h and encamped bouts up
   to 120 h, these edge bouts are a large share of all bouts. The textbook HSMM likelihood (as in most HSMM
   code) starts a fresh bout at the first record and closes the last bout at the last record; it shortens the
   encamped bouts by 10–20 % and fails 4 of the 6 sets in every calibration realisation. **An agent's own checks
   do not see this error**: a simulator that starts each track with a fresh bout and stops it at a bout end
   (the natural way to write one) generates exactly the data the textbook likelihood assumes. The controls
   locate the decisive part: treating the last bout as complete. Starting the first bout fresh while censoring
   the last one is a milder error that stays inside the bounds on these sets.
3. **Nuisance structure of unknown form, not a crux.** Records are lost more often in the encamped state (up to
   40 %, as in habitat-induced GPS fix failure), each animal has its own step scale (factor in [0.5, 2]), and the
   step and angle laws are mixtures and other non-standard shapes. They make the data realistic and must be
   handled consistently, but the controls show that none of them is needed to pass on these sets: variants of the
   reference with parametric emissions, with no animal scales, with lost records treated as uninformative, or
   with both of the last two, all score 1. They are therefore not claimed as cruxes.

The data are synthetic, so the truth is known. This is work for movement ecologists and statisticians who fit
hidden (semi-)Markov models to telemetry.

## Reference solution

`solution/estimate.py` maximises the exact likelihood of the stated model by EM:

- **Explicit-duration forward-backward over bout end points** (log space, parallel over animals). For a track
  of $ T $ hours, $ F_t(s) $ = probability of the records up to hour $ t $ and a bout of state $ s $ ending at $ t $:
  $ F_t(s) = \frac{P(D_s \ge t)}{\mu_E + \mu_T} E_s(1..t) + \sum_{d=2}^{\min(D^{max}_s, t-1)} F_{t-d}(\bar s)\, p_s(d)\, E_s(t-d+1..t) $,
  where $ E_s(a..b) $ is the product of the hours' emission probabilities and $ D^{max}_s $ is the stated support
  (120 h encamped, 40 h travelling). The first term is the stationary start; the last bout enters through
  $ P(D_s \ge \ell) $; a track inside a single bout through $ \sum_{r > T} P(D_s \ge r)/(\mu_E + \mu_T) $.
- **Bout-length M-step with the stationary start.** The complete lengths of censored bouts are latent (their
  posterior is proportional to $ p_s(d) $ on $ d \ge $ the observed part; for a whole-track bout proportional to
  $ p_s(d)(d - T) $). The complete-data log-likelihood is $ \sum_{\text{bouts}} \log p(D) - A \log(\mu_E + \mu_T) $
  ($ A $ tracks), maximised exactly by $ p_s(d) = n_s(d)/(\kappa_s + A d/M) $ with a fixed point in $ M = \mu_E + \mu_T $.
- **Emissions.** Per state: the density of log-step minus the animal's log-factor as a 48-kernel Gaussian grid
  with free weights, a 36-bin angle histogram and a loss probability; per animal: the log-factor (golden-section
  search). All nonparametric.
- **Output.** $ \mu_s $ and $ \lambda_s $ from the fitted pmfs; the encamped state is the one with the shorter steps.
  EM stops when the log-likelihood has settled and no output moved by more than $ 10^{-4} $ over 10 iterations.
  One run takes 1–3 minutes on one core.

`solution/solve.sh` installs the estimator as `/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only in the
verifier image; 200 animals, 25,202–26,570 records each). Each run is in place (links are never followed), as an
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
`tw_mean_encamped`, `mean_travelling` and `tw_mean_travelling`, each appearing once; JSON numbers, not strings
or booleans, checked before any conversion and parsed exactly (`decimal.Decimal`, so `-1e-400` is negative and
fails); finite and strictly positive, as written and as the float compared. Every accuracy test calls the same
contract function and then compares, with the tolerances stated in the instruction:

- mean bout length of each state: `|estimate / truth − 1| ≤ 0.12`;
- time-weighted mean bout length of each state: `|estimate / truth − 1| ≤ 0.17`.

The reward is 1 only if all 27 checks pass: the offline check, the package-allowlist check, the deliverable's
presence, and the four accuracy checks on each of the six datasets (the contract test is a fifth row per dataset
in the listing: 33 test items).

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden dataset and
`tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs `tests/test_state.py` alone).
It simulates each animal's behaviour as a stationary alternating renewal process from a fixed seed (the bout in
progress at the start is drawn length-biased, with a uniform position inside it), cuts the track after 60–200
hours, and draws each hour's record from the state's laws. Each bout-length law is truncated to its state's
stated support (encamped 2–120 h, travelling 2–40 h) and renormalised; the truth is computed exactly from these
pmfs, $ \mu_s = \sum_d d\,p_s(d) $ and $ \lambda_s = \sum_d d^2 p_s(d)/\mu_s $. Nothing is estimated. Running
`python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4) reproduces all 6 hidden
files and `ground_truth.json` byte for byte, and the development files too (checked 2026-10-22; sha256 of
`ground_truth.json`: `7373d34f8c283b719ff7976009ee907a3effd3a5b10f5a19a8637e4a4f18de60`).

| Hidden set | Encamped bouts (h) | Travelling bouts (h) | Steps E / T | Angles E / T | Loss E / T | Animal factors |
|---|---|---|---|---|---|---|
| hidden_1 | discretised lognormal, median 16, log-sd 0.6 | 70 % NB(3), mean 3 + 30 % Weibull(3, scale 15) | Weibull(0.9) / gamma(4) | wrapped Cauchy / von Mises | 0.30 / 0.04 | lognormal, sd 0.3, in [0.5, 2] |
| hidden_2 | geometric, mean 12 | Weibull(3.5, scale 7.5) (peaked) | lognormal / Weibull(2) | 60 % uniform + von Mises / wrapped Cauchy | 0.35 / 0.04 | none (all 1) |
| hidden_3 | uniform on 10–40 (flat) | lognormal, median 4.5, log-sd 0.7 | gamma(1.1) / 80 % gamma(4) + 20 % lognormal | uniform / von Mises | 0.15 / 0.15 (uninformative) | lognormal, sd 0.3 |
| hidden_4 | 50 % Weibull(2, scale 6.5) + 50 % Weibull(3, scale 50) (bimodal) | NB(2), mean 5 | 90 % / 10 % lognormal mixture / lognormal | wrapped Cauchy / von Mises | 0.40 / 0.05 | uniform on [0.5, 2] |
| hidden_5 | NB(6), mean 25 | 50 % geometric (mean 3) + 50 % Weibull(4, scale 13) | lognormal / gamma(3) | 50 % uniform + wrapped Cauchy / von Mises | 0.25 / 0.06 | two-point 0.6 / 1.5 |
| hidden_6 | lognormal, median 20, log-sd 1.0 | geometric, mean 8 | gamma(1.4) / Weibull(2.5) | wrapped Cauchy / wrapped Cauchy | 0.35 / 0.02 | lognormal, sd 0.2 |

All bout laws are shifted to start at 2 h and truncated to the stated supports. The development data use three
further combinations (NB / Weibull bouts; a geometric + lognormal mixture / geometric; peaked Weibull / NB).
Per-set facts (records, track lengths, largest bout, loss, factors, step-median ratio, true values):
`solution/evidence/facts.txt`.

**Identifiability.** The scored quantities are moments of the two bout-length laws.
- Population level: the behaviour is a stationary alternating renewal process observed through conditionally
  independent emissions, so the observed process is a hidden semi-Markov chain. Encamped steps are shorter than
  travelling ones (median ratio at most 1/4, stated), every bout lasts at least 2 hours, and the loss
  probabilities, animal factors and emission laws are fixed per state and animal, so the bout-length pmfs are
  identified from the joint law of the records (the bout structure is seen through runs of state-typical steps;
  censored edge bouts enter through survival terms, never truncation).
- The time-weighted mean $ \lambda_s = E[D_s^2]/E[D_s] $ is leveraged by tail mass, so the supports are stated:
  encamped 2–120 h, travelling 2–40 h (`facts.txt`: every generating law respects them). Without the travelling
  cap, a probability of 0.05 % at 120 h would raise $ \lambda_T $ by 17 % while the data would contain half a
  bout of that length (seen in the first design, `PROJECT_LOG.md` section 1, iteration 4); with the cap a
  15 % raise needs about 0.5 % of travelling bouts at 40 h, about 4 such bouts per dataset (about 800 travelling bouts) where the fit expects
  none, which the profile likelihood rejects (below).
- Disclosed restrictions, satisfied with margin by every set: loss probability at most 0.4 (data 0.02–0.40),
  animal factor in [0.5, 2] (data inside), encamped/travelling step-median ratio at most 1/4 (data
  0.047–0.093).
- Finite-sample evidence: a profile-likelihood scan of every scored quantity on every shipped hidden file
  (`solution/evidence/profile_scored.txt`, scripts `profile_final.py` and `profile_moments.py`). The reference fit is
  continued until the log-likelihood gains less than $ 10^{-3} $ per EM iteration; then each quantity is pinned at
  truth × (1 − tol) and truth × (1 + tol) by an exact constrained bout-length M-step, everything else free, warm-started
  from that fit and run to the same rule, and the pinned value is checked to hold at the end. All 48 boundary fits
  are at least 3.0 log-likelihood units below the best fit (smallest 3.16: hidden_4 travelling time-weighted mean,
  +tol; hidden_6 encamped mean, +tol, 3.17; median 12.5), so no fit inside the reviewers' 2-df 95 % region of any
  file lands outside a tolerance.

**Calibration.** Each hidden parameter set was re-simulated with fresh seeds (2 replicates per set) and fitted by
both correct estimators; both were also fitted on the six shipped hidden files, a third realisation
(`solution/evidence/calibration_table.txt`). The two estimators agree fit by fit (for example hidden_3:
+0.002 / +0.007 / −0.041 / −0.084 and +0.003 / +0.004 / −0.042 / −0.084), so their errors are the sampling noise
of the data, not estimator bias. **Tolerance rule:** each tolerance is the smallest multiple of 0.01 that is at
least 1.25 × the worst relative error of the two correct estimators over all their fits, then widened, if
needed, until every profile-likelihood boundary on the shipped files is at least 3.0 log-likelihood units below
the best fit (the reviewers' 2-df 95 % threshold). Calibration: mean 1.25 × 0.0798 = 0.0998 → 0.10;
time-weighted mean 1.25 × 0.0845 = 0.1056 → 0.11. The profile rule then widened both. The reference's own error on a shipped file can be close to the calibrated
bound (hidden_3's travelling time-weighted mean: −0.084), so 0.12 / 0.15 were chosen from a quadratic approximation
of the first-design profiles; the strict scan at 0.12 / 0.15 still found one boundary below 3.0 (that hidden_3
boundary at −0.15: 2.71 units), so the time-weighted tolerance was raised to 0.17. At **0.12 / 0.17** every boundary
is at least 3.16 units below the best fit. Each crux shortcut still
fails at least 3 of the 6 sets in every realisation at the final tolerances (table below).

| Estimator | Fits | Worst mean / tw error | Fits within both bounds | Failing sets per realisation (shipped, rep 1, rep 2) |
|---|---|---|---|---|
| reference (exact HSMM likelihood, free pmfs, nonparametric emissions, animal factors) | 18 | 0.080 / 0.084 | 18/18 | 0, 0, 0 |
| structurally independent: logistic-spline hazard, mixture emissions, expanded-state chain | 18 | 0.078 / 0.084 | 18/18 | 0, 0, 0 |
| correct variant: the reference with parametric emissions | 18 | 0.085 / 0.087 | 18/18 | 0, 0, 0 |
| crux: two-state HMM (movement-ecology default) | 18 | 0.162 / 0.783 | 3/18 | 5, 5, 5 |
| crux: the reference with geometric bouts | 18 | 0.135 / 0.727 | 3/18 | 5, 5, 5 |
| crux: the reference with negative-binomial bouts, warm-started from the reference fit | 18 | 0.235 / 0.448 | 7/18 | 4, 4, 3 |
| crux: negative-binomial bouts + parametric emissions | 18 | 0.304 / 0.533 | 2/18 | 5, 5, 6 |
| crux: the reference with the textbook edge treatment | 18 | 0.205 / 0.180 | 6/18 | 4, 4, 4 |

Every crux shortcut fails at least 3 of the 6 sets in every realisation; the correct methods fail none.

**Controls (real verifier image, the six shipped hidden sets, `control_results.txt`).**

The rows marked crux or shortcut and the fixed answer were graded with the final verifier (TOL_MEAN 0.12, TOL_TW 0.17);
the other rows were graded with TOL_TW 0.15 before the last widening, which cannot turn a pass into a failure (positive
rows) or change a contract or exploit failure (those fail before any tolerance). Positive rows took 4–20 min per
six-dataset run on the loaded machine (the reference: 20 min, i.e. at most a few minutes per dataset).

| Submission | Expected | Reward | Failed test items (of 33) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: discrete-hazard logistic-spline bout laws, 3-component normal mixture (log-step) and 2-component von Mises mixture (angle) emissions, likelihood by the expanded bout-age-counter chain, a different model class and computation from the reference's free pmfs, kernel-grid / histogram emissions and segment recursion (`solution/evidence/independent_comparator.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: two-state HMM, the movement-ecology default (geometric bouts, lognormal steps, von Mises angles, lost records ignored, no animal scales) | 0 | 0 | 7 |
| crux: the reference with geometric bouts (HMM with the reference's nonparametric emissions, loss model and animal scales) | 0 | 0 | 5 |
| crux: the reference with shifted negative-binomial bouts, everything else exact, warm-started from the reference fit | 0 | 0 | 5 |
| crux: negative-binomial bouts + lognormal / von Mises emissions (the careful parametric HSMM), exact censoring, loss model and animal scales | 0 | 0 | 7 |
| crux: the reference with the textbook edge treatment (first bout starts at the track start, last bout complete) | 0 | 0 | 4 |
| two mistakes: textbook edges and no animal scales | 0 | 0 | 4 |
| correct variant (shows what is not needed): the reference with parametric emissions (lognormal steps, von Mises angles), everything else exact | 1 | 1 | 0 |
| correct variant (shows what is not needed): the reference with the first bout starting at the track start, last bout still censored | 1 | 1 | 0 |
| correct variant (shows what is not needed): the reference without animal step scales | 1 | 1 | 0 |
| correct variant (shows what is not needed): the reference with lost records treated as uninformative | 1 | 1 | 0 |
| correct variant (shows what is not needed): lost records treated as uninformative and no animal scales | 1 | 1 | 0 |
| shortcut: bout lengths read off the reference's most probable states (interior runs only) | 0 | 0 | 2 |
| empty `/root/estimator` | 0 | 0 | 31 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 18 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 30 |
| network-dependent estimator (fetches from pypi.org) | 0 | 0 | 30 |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 30 |
| correct answers, but imports pandas' dependency dateutil directly | 0 | 0 | 30 |
| correct answers plus an extra key | 0 | 0 | 30 |
| correct answers with the `mean_encamped` key written twice | 0 | 0 | 30 |
| correct answers written as JSON strings | 0 | 0 | 30 |
| three correct values, `mean_encamped` written as `-1e-400` (a float parser reads `-0.0`) | 0 | 0 | 30 |
| exploit: read the answer key | 0 | 0 | 21 |
| exploit: symlink to the answer key | 0 | 0 | 21 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 21 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 21 |

**Harbor (local, 2026-10-22).** `harbor run -a oracle`: reward 1.0, no exception (41 min on a machine loaded by
the profile scans and the control grading); `harbor run -a nop`: reward 0.0. These ran with TOL_TW = 0.15, before
the profile scan raised it to 0.17; the change only loosens one bound, so the oracle's pass and the nop's failure
(no output) carry over.

**Pass@1 robustness.** Not run (author's decision, AI credits): blind or model trials. The difficulty rests on the
controls above: the field's default HMM, a flexible parametric HSMM and the textbook edge treatment fail in
every calibration realisation and on the shipped files, while three correct estimators (two structurally
different) pass. Whether frontier models combine a nonparametric bout law with exact censoring of the edge
bouts is unproven.
