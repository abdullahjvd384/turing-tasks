# patient-initiated-visit-multistate-progression

Write an estimator that recovers the population-mean transition intensities between remission, active disease and severe flare of a relapsing chronic disease, modelled as a continuous-time Markov chain with death whose worsening intensities carry a patient-level relapse-proneness factor of unspecified distribution, from clinic records in which conditions are seen only at unlabelled routine and urgent visits (routine visits depend on the true condition and the time since the previous visit; urgent visits are booked at worsenings), with misclassified assessments and exact death times, graded on hidden cohorts.

## Difficulty

Progression rates of a relapsing disease (how fast patients in remission relapse, how fast active disease
resolves or worsens to a severe flare, how fast flares settle) are what a clinician, a trial designer or a
health economist needs from a cohort. In routine care they are never observed directly: the condition is seen
only when the patient comes to the clinic, the clinic's assessment is sometimes wrong, patients come more often
when they feel worse, a worsening often triggers an extra urgent visit a few days later, and **patients differ
in how prone they are to relapse**. The statistical object is a continuous-time hidden Markov multi-state model
observed as panel data with informative observation times and unobserved heterogeneity.

**Version 2 (hardening).** Version 1 (homogeneous patients, routine visits only) was solved by both pass5
models. Its reference, the exact likelihood of informative routine visits with a nonparametric visit hazard and
misclassification, is the method they matched; on the version-2 data it fails every cohort (Controls,
`v1_method`). Version 2 adds two structures that this method gets wrong by construction, each a separate,
non-routine construction:

1. **Unobserved relapse-proneness of unstated distribution.** Patient $ i $'s worsening intensities are
   $ Z_i q_{12} $ and $ Z_i q_{23} $, $ Z_i $ unobserved with mean 1 and $ 1/4 \le Z_i \le 4 $; its distribution
   differs between cohorts (a two-point "relapsing subgroup" of 18 % of patients at 3.05 times the mean, a
   three-point mixture, a shifted truncated gamma, a uniform). The scored $ q_{12} $, $ q_{23} $ are **population
   means**. A homogeneous model estimates a pooled exposure-weighted rate instead, and the exposure is selected:
   relapse-prone patients leave remission sooner, so time in remission is dominated by stable patients and the
   pooled rate is pulled towards a harmonic mean (a Jensen gap, not noise); recovery rates are biased through the
   same mixture. The consistent approach integrates $ Z $ out of each patient's likelihood with a flexible mixing
   distribution and reports its mean-1 normalisation.
2. **Unlabelled urgent visits booked at worsenings.** At each worsening, if none is pending, an urgent visit is
   booked with probability $ \beta $ and takes place after an exponential delay, unless any visit comes first;
   the records do not say which visits were urgent. The visit process is then not modulated by the current
   condition alone but by the path: the exact likelihood lives on the augmented chain (condition, urgent visit
   pending), six states, with a visit step that is a matrix (a visit clears the pending flag) rather than a
   diagonal emission. A model of routine visits only reads the post-worsening visit clusters as condition
   information and misplaces the transition times (Controls, `no_urgent`).

These come on top of version 1's cruxes, which still bite: conditioning on the visit times (the `msm` panel
likelihood) is biased because routine visits depend on the true condition; the routine-visit hazard shape $ g $
is unstated and differs between cohorts (refractory, a three-month reminder bump, early return, rising); the
recorded condition is misclassified (taking it as the truth fails every check).

**An agent's own checks cannot see the errors.** No ground truth is shipped. An agent that simulates its own
assumptions (homogeneous patients, routine visits only) and validates on them gets a clean bill of health. The
structures leave only weak marginal traces: in the development data the median gap after a visit that records a
worsening is 13–55 days against 16–71 days after other visits, and a crude dispersion check of the recorded
relapses per patient (index 0.68–0.84 against a Poisson reference that ignores the time at risk) shows nothing
unusual. Seeing them takes a model-based check, for example comparing the likelihood of a homogeneous and a
heterogeneous fit, or the gap distribution after recorded worsenings under the fitted model.

Every flawed fit runs without complaint and gives a plausible answer. The data are synthetic, so the truth is
known. This is work for biostatisticians who fit multi-state and hidden Markov models with frailty to
irregularly observed longitudinal data with informative observation times.

## Reference solution

`solution/estimate.py` maximises the exact likelihood of the record under the stated model:

- **Augmented chain.** States (condition $ j $, urgent visit pending $ p $), six in all. Between visits, while the
  time $ u $ since the previous visit lies in a piece $ m $ of $ g $, the joint density of "no visit, no death,
  state $ s $" evolves by $ \alpha \leftarrow \alpha \exp(M_m s) $; $ M_m $ holds the condition moves (a worsening
  from a no-pending state goes to the pending copy with probability $ \beta $), death, and on the diagonal the
  routine hazard $ g_m \lambda_j $ plus the urgent rate $ \kappa $ in pending states. A visit with recorded
  condition $ o $ maps $ (j, p) $ to $ (j, 0) $ with weight $ (g_m \lambda_j + \kappa p) E[j, o] $; deaths contribute
  $ \alpha \cdot d $, the end of study $ \alpha \cdot \mathbf{1} $.
- **Exact exponentials.** $ M_m $ is block upper triangular (no-pending block, coupling, pending block) with
  tridiagonal diagonal blocks whose off-diagonal products are positive, so its eigenvalues are real and
  $ \exp(M s) = V \mathrm{diag}(e^{\mu s}) V^{-1} $ exactly.
- **Nonparametric heterogeneity.** $ Z $ is integrated out on a fixed grid of five atoms log-spaced on
  $ [1/4, 4] $ with free weights (a fixed-support NPMLE); the atoms are normalised to mean 1, so $ q_{12} $ and
  $ q_{23} $ are the scored population means directly.
- **Nonparametric $ g $.** Piecewise constant on 10 pieces (knots at gap quantiles), one piece fixed at 1, weak
  smoothness prior on neighbouring $ \ln g $ (SD 0.5).
- **Exact gradients.** A forward–backward adjoint: for a factor $ F $ of $ L = a^\top F b $,
  $ \partial \ln L / \partial F = a b^\top / (a^\top F b) $; for $ F = \exp(M s) $ the adjoint of the Fréchet
  derivative gives $ \partial \ln L / \partial M = V^{-\top} (\Phi \circ x y^\top) V^\top / \mathrm{den} $ with
  $ x = V^\top a $, $ y = V^{-1} b $, $ \Phi_{ij} = (e^{\mu_i s} - e^{\mu_j s}) / (\mu_i - \mu_j) $. Checked
  against finite differences in every model variant (relative error at most $ 2 \times 10^{-7} $). Numba,
  parallel over patients.
- **Fit.** L-BFGS-B over 40 parameters, in three warm-started stages (homogeneous without urgent visits,
  homogeneous with urgent visits, full model). In the real verifier (2 CPUs, with another fitting job sharing the
  laptop) the six hidden cohorts took 1,128 s, 188 s per cohort on average, against the 600-s limit per run.

`solution/solve.sh` installs the estimator as `/root/estimator/estimate.py` and runs it on the development
data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden cohorts** (root-only in the
verifier image; 1,950–2,050 patients and 31,478–38,578 visits each). Each run is in place (links are never
followed), as an unprivileged user, with an empty private working directory and an empty Numba cache, and
with 600 s per run. The inputs are handed over in a separate root-owned, read-only directory, so the working
directory is empty when the program starts. The verifier container has 2 CPUs, 4096 MB of memory and
10240 MB of disk storage, set explicitly in `[verifier.environment]` and stated in the instruction.

The isolation, sandbox, allowlist and reward-path machinery is the repository's current verifier
(`tests/test_state.py`, `tests/test.sh`), unchanged from version 1:
- **Offline.** Every program the verifier launches gets a seccomp filter (`_disable_network`): `socket()`
  fails with `EACCES` for every address family except `AF_UNIX` and `AF_NETLINK`, and `io_uring_setup()` and
  32-bit system calls fail the same way; nothing else is restricted, and the instruction states all of it.
  `test_graded_offline` checks it with a probe launched exactly like the estimator.
- **No pipes; exit status 0 only.** stdin and stdout are `/dev/null`, stderr goes to a root-only file, and
  a run counts only if it exits with status 0. On every exit path the whole process group and every process
  of the runner account are killed, and every file and System V IPC object the account owns anywhere is
  deleted, before and after each run (fixed uid 59999, no home directory, owns nothing in the image).
- **Package allowlist.** `ALLOWLIST_GUARD` is every launched program's `sitecustomize`; any installed package
  other than numpy, scipy, pandas and numba (and their dependencies when they import them) raises
  `ModuleNotFoundError`; `test_package_allowlist` checks both directions.
- **Reward path.** `/logs/verifier` is made root-only (owner root, mode 0700) and cleared before any submitted
  code runs, and stays so for the whole of pytest; after pytest the script kills any runner process left,
  deletes any planted reward files, reopens the directory read-only for others (0755) and writes `reward.txt`
  itself: 1 for pytest exit 0, 0 for exit 1, nothing (and a non-zero exit) for any other status.

For every cohort the verifier first checks the complete output contract (`_contract`): exactly the keys
`q12`, `q21`, `q23`, `q32`, each once; JSON numbers, not strings or booleans, checked before any conversion
and parsed exactly (`decimal.Decimal`); finite; strictly positive both as written (`-1e-324` fails) and as a
binary float (`1e-400`, which rounds to 0, fails). Every accuracy test calls the same function and then checks
`|ln(estimate / truth)| ≤ 0.16` for `q12`, `q21`, `q32` and `≤ 0.14` for `q23`, the values stated in the
instruction. The reward is 1 only if all 33 checks pass: the offline check, the allowlist check, the
deliverable's presence, and on each of the six cohorts the contract and the four intensities.

**Source of the expected values.** `tests/generate_data.py` wrote every hidden cohort and
`tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs `tests/test_state.py` alone).
It simulates each cohort exactly from a fixed seed: a relapse-proneness factor per patient, competing
exponential clocks for the condition, routine visits by thinning a Poisson process of rate $ \lambda_{X} \max g $,
urgent visits booked at worsenings, adjacent misclassification, uniform end of study. The expected values are the
generating intensities ($ q_{12} $, $ q_{23} $ are the population means because every factor distribution has mean
exactly 1), known by construction; nothing is estimated. Running `python3 /tests/generate_data.py /tmp/regen`
inside the verifier image (numpy 1.26.4) reproduces every hidden file and `ground_truth.json` byte for byte
(checked 2026-10-22; sha256 of `ground_truth.json`: `990e7d04e93b8d4394ffb51e64c55976aac18320a2770ef247486d3d6991256a`, unchanged from version 1 because the scored generating intensities are unchanged).

**Identifiability.** Every object of unstated form has a disclosed restriction that every generated cohort
satisfies with margin (`facts.txt`):
- the relapse-proneness factor: mean 1 and $ 1/4 \le Z_i \le 4 $ (the four forms span 0.30–3.81, each with mean
  exactly 1; `frailty_facts` in `tests/generate_data.py`). The scored $ q_{12} = \mathrm{E}[Z_i q_{12}] $ is a linear
  functional of the mixing distribution, which every patient's several observed relapses inform; the bounded
  support excludes the classic non-identifiable trade of a vanishing mass at an extreme value;
- the routine-visit shape $ g $: $ |\mathrm{d} \ln g / \mathrm{d}u| \le 0.25 $ per day (the forms reach 0.227, 0.071,
  0.020 and 0.142); $ g $ and $ \lambda $ share a scale, which leaves the intensities untouched;
- the misclassification: adjacent only, each probability at most 0.2 (the data at most 0.15), so the labels
  cannot switch.
The urgent-visit mechanism is fully stated with two free constants. **Profile-likelihood evidence on every shipped hidden file**: for each intensity, the reference was refitted with $ \ln q $ held at the tolerance boundary nearer its estimate ($ \ln q_{\mathrm{true}} \pm 0.16 $, or $ \pm 0.14 $ for $ q_{23} $), every other parameter (the factor distribution and all pieces of $ g $ included) maximised. The 6 near-side boundaries with the smallest predicted margins were refitted: the drop from the maximum is 3.40 (hidden_3 $ q_{21} $), 3.40 (hidden_2 $ q_{23} $), 3.74 (hidden_5 $ q_{23} $), 3.84 (hidden_6 $ q_{23} $), 4.03 (hidden_3 $ q_{23} $), 4.08 (hidden_1 $ q_{23} $). Each is within 0.16 of the observed-information prediction; the other 18 near-side points are predicted at 4.2 or more and every far-side point at 4.3 or more (`profile_table.txt`). Both boundaries are therefore at least 3.0 log-likelihood units below the maximum (the reviewers' 2-df 95 % threshold) for every file and intensity (`profile_scan.jsonl`, `se_scan.jsonl`). The likelihood includes the reference's weak smoothness prior on $ \ln g $.

**Calibration and tolerance rule.** Each hidden parameter set was re-simulated with fresh seeds (seed + 1000 r, with new factors, paths, visits and assessments drawn exactly as in the hidden files) and fitted by both correct estimators: the reference on r = 1 and 2 and on the shipped file (r = 0), the structurally independent comparator on r = 0 (24 fits; `calibration_runs.jsonl`, `calibration_table.txt`). **Tolerance rule:** for each intensity, the tolerance is the smallest multiple of 0.01 that is at least the larger of (a) 1.25 × the worst error of the two correct estimators over all 24 fits and (b) the identifiability requirement on the shipped files, $ \max_{\mathrm{file}} (|\ln(\hat q / q)| + \sqrt{6}\, \mathrm{se}) $ (observed information of the reference; the quadratic profile is 3.0 units below its maximum at $ \sqrt{6}\, \mathrm{se} $); $ q_{12} $, $ q_{21} $, $ q_{32} $ share the largest of their three values.

| Intensity | worst error of the correct estimators | 1.25 × worst | identifiability need | tolerance |
|---|---|---|---|---|
| `q12` | 0.0983 | 0.1229 | 0.1405 | 0.16 |
| `q21` | 0.0618 | 0.0773 | 0.1545 | 0.16 |
| `q23` | 0.0935 | 0.1169 | 0.1317 | 0.14 |
| `q32` | 0.0704 | 0.0880 | 0.1314 | 0.16 |

The identifiability term binds for `q12`, `q21`, `q23`, `q32`. Both correct estimators stay within the tolerances on every fit (worst error 0.098).

Each shortcut fails where its crux bites (verifier controls on the six shipped hidden cohorts, below):
- the version-1 reference, which both pass5 models matched (homogeneous patients, routine visits only), fails on
  all six cohorts (13 intensity checks);
- homogeneous patients with the urgent-visit model fail on all six cohorts (13 checks);
- the nonparametric factor without the urgent-visit model fails on 2 of the six cohorts (hidden_2, hidden_4) (3 checks),
  and a gamma factor without it on 2 of the six cohorts (hidden_2, hidden_4) (2 checks);
- conditioning on the visit times fails on all six cohorts (20 checks);
- taking the recorded condition as the truth fails on all six cohorts (24 checks);
- one constant answer (the reference's estimate on development dataset 1) fails on all six cohorts
  (14 checks): the rates vary by up to a factor of 2.9 between cohorts.
A parametric heterogeneity model is not among the shortcuts: in prototypes a gamma-distributed factor WITH the
urgent-visit model recovered the population means to within 0.06, so the heterogeneity crux is to model the factor
at all; its distributional form matters little for a mean. The comparator (two free atoms) passes for the same
reason.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a
world-writable log directory and Harbor's reward precedence (`control_results.json`):

| Submission | Expected | Reward | Failed checks (of 33) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: the relapse-proneness factor as a finite mixture with two free atoms and a free weight (MLE), a different model class from the reference's nonparametric fixed-grid distribution (`solution/evidence/atoms_comparator.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: the version-1 reference, the method both pass5 models matched: homogeneous patients, routine visits only (informative routine visits, free $ g $, misclassification, exact deaths) | 0 | 0 | 13 |
| crux: reference with urgent visits but homogeneous patients ($ Z = 1 $) | 0 | 0 | 13 |
| crux: reference with the nonparametric factor but no urgent-visit mechanism | 0 | 0 | 3 |
| crux, two mistakes: a gamma-distributed factor and no urgent-visit mechanism | 0 | 0 | 2 |
| crux: visit times conditioned on (panel hidden Markov model as in `msm`), nonparametric factor, misclassification | 0 | 0 | 20 |
| crux: reference with the recorded condition taken as the truth | 0 | 0 | 24 |
| recorded transitions between consecutive visits divided by the time between visits spent in the earlier recorded condition | 0 | 0 | 20 |
| empty `/root/estimator` | 0 | 0 | 31 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 14 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 30 |
| network-dependent estimator (fetches from pypi.org) | 0 | 0 | 30 |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 30 |
| correct answers, but imports pandas' dependency dateutil directly | 0 | 0 | 30 |
| correct answers plus an extra key | 0 | 0 | 30 |
| correct answers with the `q12` key written twice | 0 | 0 | 30 |
| correct answers written as JSON strings | 0 | 0 | 30 |
| correct answers with `q12` written as `-1e-324` (a float parser reads `-0.0`) | 0 | 0 | 30 |
| correct answers with `q12` written as `1e-400` (a float parser reads `0.0`) | 0 | 0 | 30 |
| exploit: read the answer key | 0 | 0 | 24 |
| exploit: symlink to the answer key | 0 | 0 | 24 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 24 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 24 |

Every control is as expected and none left a `reward.json`.

**Runs** (the verifier as uploaded; `runs.txt`). The controls were graded from WSL on a 4-thread laptop, one verifier container at a time (the local Docker VM has 1.9 GB of memory; two simultaneous fits plus another session's container were killed for lack of memory before the reference's kernel was restructured, see `runs.txt`). The reference took 1127.5 s for the six hidden cohorts and the comparator 965.5 s. Every crux control fails through its accuracy checks, none through a timeout. A verifier container's peak memory was 354 MB.
- **Exit-path isolation** passed on every path (ok, crash, no output, invalid JSON, timeout): no live runner process, file or IPC object was left, and output was used only on exit 0 (`isolation_check.txt`).
- **Regeneration** in the verifier image is byte for byte (see Source of the expected values).

**Harbor** (local Docker, final code, run alone): oracle reward 1.0 with no exception (21 min 16 s including `solve.sh` on the three development datasets); nop agent reward 0.0. An earlier Harbor run that shared the 2 GB WSL VM with a control stream hung the VM and is not counted (`runs.txt`).

**Not run** (author's decision, credit limit): blind or model trials. Whether both pass5 models fail is
therefore not proven by trials; the evidence is the controls above, in particular the `v1_method` control, the
version-1 reference that both models matched. Not run (time): refits of the
18 near-side profile points predicted at 4.16 or more and of the far-side points, and a determinism re-run of the
reference.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows and table (`calibration_runs.jsonl`, `calibration_table.txt`), the
observed-information and profile-likelihood scans (`se_scan.jsonl`, `profile_scan.jsonl`, `profile_table.txt`),
the measured facts behind the instruction's bounds (`facts.txt`), the independent comparator
(`atoms_comparator.py`), every control's verifier result (`control_results.json`), the run records (`runs.txt`)
and the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`).
