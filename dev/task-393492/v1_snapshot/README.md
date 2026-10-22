# patient-initiated-visit-multistate-progression

Write an estimator that recovers the transition intensities between remission, active disease and severe flare of a relapsing chronic disease, modelled as a continuous-time Markov chain with death, from clinic records in which conditions are seen only at patient-initiated visits whose intensity depends on the true current condition and on the time since the previous visit, with misclassified assessments and exact death times, graded on hidden cohorts.

## Difficulty

Progression rates of a relapsing disease (how fast patients in remission relapse, how fast active disease
resolves or worsens to a severe flare, how fast flares settle) are what a clinician, a trial designer or a
health economist needs from a cohort. In routine care they are never observed directly. The condition is
seen only when the patient comes to the clinic, the clinic's assessment is sometimes wrong, and **patients
come when they feel worse**. The statistical object is a continuous-time multi-state (hidden Markov) model
observed as panel data, and the textbook method (Kalbfleisch–Lawless panel likelihood with misclassification
and exact death times, as in the R package `msm`) conditions on the visit times as if they were fixed.

The instruction states the condition model exactly (adjacent transitions and death from every condition,
constant intensities), the visit mechanism's structure (intensity $ g(u) \lambda_{X(t)} $, with $ u $ the time
since the previous visit), the misclassification pattern and its bound, and the tolerance. What makes the
stated model hard to estimate correctly:

1. **Informative, condition-dependent visit times.** In the hidden cohorts a patient in a severe flare
   visits 8 to 10 times as often as one in remission (the ratio $ \lambda_3 / \lambda_1 $ is 8.0–10.0),
   so the times of the visits carry information about the hidden condition: a long silence means the
   patient was probably in remission, a cluster of short gaps that the patient was probably in a flare.
   Conditioning on the visit times, as the panel likelihood does, is valid only when visit times are
   non-informative. Here it fails on every hidden cohort (20 of the 24 intensity checks; Controls). The likelihood of the record must contain the visit process itself: between visits the
   joint density of "no visit, no death, condition $ k $" evolves by $ \exp((T - g \Lambda) s) $, with $ T $
   the sub-generator of the living conditions and $ \Lambda = \mathrm{diag}(\lambda) $, a Markov-modulated
   Poisson process of visits whose modulating chain is the disease itself; each visit contributes
   $ g(u) \lambda_k $ times the assessment probability.
2. **A visit-hazard shape of unstated form.** How likely a patient is to return also depends on the time
   since the last visit, through a function $ g $ whose form is not given and differs between datasets.
   The hidden cohorts use four shapes: a **refractory** shape, $ 1 - 0.85 e^{-u/25} $ (patients rarely return
   within the first weeks; hidden_2, hidden_6); a **three-month review reminder**, a bump of the return hazard
   around 90 days, $ 0.35 + 1.6 e^{-((u - 90)/18)^2} $ (hidden_3, hidden_5); an **early-return** shape,
   $ 0.4 + 1.6 e^{-u/40} $ (hidden_4); and a **rising** shape, $ 0.3 + 1.7 (1 - e^{-u/40}) $ (hidden_1). The
   development data use the first three. Because the gap lengths are also
   the evidence about the hidden condition, a wrong $ g $ is read as condition information. A Markov-modulated
   Poisson process with constant visit rates ($ g \equiv 1 $) fails on five of the six cohorts, and a
   parametric Weibull-type $ g $ fits the monotone shapes but fails on both reminder cohorts (Controls). The consistent approach estimates $ g $
   nonparametrically together with everything else.
3. **Misclassified assessments and unobserved condition at death.** A recorded condition is wrong with
   probability up to 0.15 in the data, to adjacent conditions only. Taking the recorded condition as the truth
   turns every misclassification into a pair of spurious transitions and inflates every intensity: it fails all
   24 intensity checks, even with the correct visit model (Controls). Deaths are exact, but the condition just before death is unknown and must be
   integrated over.

The cruxes interact. The visit process is the evidence that separates a real short flare from a
misclassified visit (a misclassified "severe" recorded after a long gap is probably wrong; one inside a burst
of visits probably right), and the misclassification in turn blurs what the gaps say about the condition.

**An agent's own checks cannot see the errors.** No ground truth is shipped. An agent that simulates its own
assumptions (fixed visit times, a constant or Weibull visit hazard) and validates on them gets a clean bill of
health, unless its simulator contains condition-dependent visits with a non-trivial return-time shape. The
structure is discoverable from the data: gap lengths depend strongly on the recorded condition (in the
development data the median gap after a visit recorded as remission is 2.5–6.6 times the median gap after one
recorded as a severe flare: 82 vs 27, 32 vs 4.9 and 94 vs 37 days), and the gap distribution differs between
datasets.

Every flawed fit runs without complaint and gives a plausible answer. The data are synthetic, so the truth is
known. This is work for biostatisticians who fit multi-state and hidden Markov models to irregularly observed
longitudinal data with informative observation times (outcome-dependent follow-up).

## Reference solution

`solution/estimate.py` maximises the exact likelihood of the record under the stated model:

- **Forward recursion per patient.** $ \alpha $ starts as $ \pi_0 \odot E[\cdot, o_0] $ (entry distribution
  times the assessment probabilities of the entry visit). Between two visits, while the time since the previous
  visit lies in a piece $ m $ of $ g $, $ \alpha \leftarrow \alpha \exp(M_m s) $ with
  $ M_m = T - g_m \Lambda $; at a visit with recorded condition $ o $, $ \alpha_k \leftarrow \alpha_k g_m \lambda_k E[k, o] $;
  the record ends with $ \alpha \cdot d $ (death at the exact time, $ d $ the death intensities) or
  $ \alpha \cdot \mathbf{1} $ (end of study). $ \exp(M s)[j, k] $ is the probability of being in condition
  $ k $ at time $ s $ with no visit and no death in between, starting from $ j $.
- **Exact matrix exponentials.** Each $ M_m $ is tridiagonal with positive off-diagonal products, hence similar
  to a symmetric matrix by a diagonal scaling: its eigenvalues are real and
  $ \exp(M s) = V \mathrm{diag}(e^{\mu s}) V^{-1} $ exactly. The recursion runs in Numba, in parallel over
  patients.
- **Nonparametric $ g $.** Piecewise constant in $ u $ on 16 pieces whose knots are quantiles of the observed
  gaps; one piece fixed at 1 ($ g $ and $ \lambda $ share a scale), with a weak smoothness penalty on
  neighbouring $ \ln g $ values (prior SD 0.5).
- **Parameters.** $ q_{12}, q_{21}, q_{23}, q_{32} $, three death intensities, $ \lambda_{1,2,3} $, 15 free
  pieces of $ \ln g $, the four misclassification probabilities and the entry distribution: 31 parameters,
  maximised jointly by L-BFGS-B on transformed scales from crude starting values (recorded transitions per
  time between visits), with one restart.

`solution/solve.sh` installs the estimator as `/root/estimator/estimate.py` and runs it on the development
data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden cohorts** (root-only in the
verifier image; 1,950–2,050 patients and 28,075–56,891 visits each). Each run is in place (links are never
followed), as an unprivileged user, with an empty private working directory and an empty Numba cache, and
with 600 s per run. The inputs are handed over in a separate root-owned, read-only directory, so the working
directory is empty when the program starts. The verifier container has 2 CPUs, 4096 MB of memory and
10240 MB of disk storage, set explicitly in `[verifier.environment]` and stated in the instruction.

The isolation, sandbox, allowlist and reward-path machinery is the repository's current verifier
(`tests/test_state.py`, `tests/test.sh`), unchanged except for the file names, the output contract and the
scored quantities:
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
`|ln(estimate / truth)| ≤ 0.19` for `q12`, `q21`, `q32` and `≤ 0.20` for `q23`, the values stated in the
instruction. The reward is 1 only if all 33 checks pass: the offline check, the allowlist check, the
deliverable's presence, and on each of the six cohorts the contract and the four intensities.

**Source of the expected values.** `tests/generate_data.py` wrote every hidden cohort and
`tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs `tests/test_state.py` alone).
It simulates each cohort exactly from a fixed seed: competing exponential clocks for the condition, visits by
thinning a Poisson process of rate $ \lambda_{X} \max g $, adjacent misclassification, uniform end of study.
The expected values are the generating intensities, known by construction; nothing is estimated. Running
`python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4) reproduces every hidden
file and `ground_truth.json` byte for byte (checked 2026-10-21; sha256 of `ground_truth.json`:
`990e7d04e93b8d4394ffb51e64c55976aac18320a2770ef247486d3d6991256a`).

**Identifiability.** The scored intensities are parameters of a fully stated model except for two objects,
each with a disclosed restriction that every generated cohort satisfies with margin (`facts.txt`):
- the visit-hazard shape $ g $: an unknown positive function with $ |\mathrm{d} \ln g / \mathrm{d}u| \le 0.25 $ per
  day (the four shapes reach 0.227, 0.071, 0.020 and 0.142). $ g $ and $ \lambda $ share a scale, which leaves
  the intensities untouched. $ g $ is common to the three conditions while $ \lambda_{X(t)} $ follows the hidden
  path, and the recorded conditions tie the hidden path to the data, so the return-time shape and the
  condition dependence are separated;
- the misclassification: adjacent only, each probability at most 0.2 (the data at most 0.15), so the recorded
  condition is correct with probability at least 0.6 in every condition and the labels cannot switch.

The entry distribution and the death intensities are free nuisance parameters. **Profile-likelihood evidence
on every shipped hidden file**: for each intensity, the reference was refitted with $ \ln q $ held at the
tolerance boundary nearer its estimate ($ \ln q_{\mathrm{true}} \pm 0.19 $, or $ \pm 0.20 $ for $ q_{23} $), every
other parameter (all 15 free pieces of $ g $ included) maximised. The six near-side boundaries with the smallest predicted margins were refitted: the drop from the maximum is 3.02 (hidden_6 $ q_{23} $), 3.76 (hidden_5 $ q_{12} $), 4.31 (hidden_2 $ q_{23} $), 6.75, 7.11 and 8.38. Each is within 0.36 of the observed-information prediction; the other 18 near-side points are predicted at 8.2 or more and every far-side point at 10.4 or more (`profile_table.txt`). Both boundaries are therefore at least 3.0 log-likelihood units below
the maximum (the reviewers' 2-df 95 % threshold) for every file and intensity (`profile_scan.jsonl`,
`se_scan.jsonl`). The likelihood includes the reference's weak smoothness prior on $ \ln g $.

**Calibration and tolerance rule.** Each hidden parameter set was re-simulated with fresh seeds (seed + 1000 r)
and fitted by both correct estimators: the reference on r = 1, 2 and on the shipped file (r = 0), the
structurally independent comparator on r = 0, 1 (`calibration_runs.jsonl`, `calibration_table.txt`).
**Tolerance rule:** for each intensity, the tolerance is the smallest multiple of 0.01 that is at least the
larger of (a) 1.25 × the worst error of the two correct estimators over all 24 calibration fits and (b) the
identifiability requirement on the shipped files, $ \max_{\mathrm{file}} (|\ln(\hat q / q)| + \sqrt{6}\, \mathrm{se}) $
(observed information of the reference; the quadratic profile is 3.0 units below its maximum at
$ \sqrt{6}\,\mathrm{se} $); $ q_{12}, q_{21}, q_{32} $ share the largest of their three values. 

| Intensity | worst error, 24 fits | 1.25 × worst | identifiability need | tolerance |
|---|---|---|---|---|
| `q12` | 0.0949 | 0.1186 | 0.1802 | 0.19 |
| `q21` | 0.1461 | 0.1826 | 0.1325 | 0.19 |
| `q23` | 0.0900 | 0.1126 | 0.1981 | 0.20 |
| `q32` | 0.0882 | 0.1103 | 0.1303 | 0.19 |

The identifiability term binds for $ q_{12} $, $ q_{23} $ and $ q_{32} $, the calibration term for $ q_{21} $ (the comparator's 0.146 on hidden_3). Both correct estimators stay within the tolerances on every one of the 24 fits.

Each shortcut fails where its crux bites (verifier controls on the six shipped hidden cohorts, below):
- conditioning on the visit times (the `msm` panel likelihood, misclassification and exact deaths modelled)
  fails on all six cohorts (20 of the 24 intensity checks);
- constant visit rates per condition ($ g \equiv 1 $) fail on five cohorts (7 checks), every shape except the
  refractory one of hidden_2;
- a parametric Weibull-type $ g $ fails on both three-month-reminder cohorts, hidden_3 and hidden_5 (4 checks): it
  can follow the monotone shapes, not a bump;
- taking the recorded condition as the truth fails every intensity check on every cohort, alone and combined with
  either of the first two shortcuts;
- one constant answer (the reference's estimate on development dataset 1) fails 14 checks, on every cohort: the
  rates vary by up to a factor of 2.9 between cohorts, and no cohort's truth lies within the tolerances of
  another's.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a
world-writable log directory and Harbor's reward precedence (`control_results.json`):

| Submission | Expected | Reward | Failed checks (of 33) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: discrete-time hidden Markov model on a one-day grid with daily visit indicators and a piecewise-linear $ \ln g $ in $ \ln(1 + u) $, a different model class from the reference's exact continuous-time likelihood with piecewise-constant $ g $ (`solution/evidence/discrete_comparator.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: continuous-time hidden Markov panel model with misclassification and exact deaths that conditions on the visit times (as `msm`): visits treated as non-informative | 0 | 0 | 20 |
| crux, two mistakes: the same, with the recorded condition taken as the truth | 0 | 0 | 24 |
| crux: joint visit model with constant visit rates per condition ($ g \equiv 1 $: a Markov-modulated Poisson process of visits), misclassification modelled | 0 | 0 | 7 |
| crux: joint visit model with a parametric Weibull-type $ g(u) = (u / 30)^{k - 1} $, misclassification modelled | 0 | 0 | 4 |
| crux: joint visit model with the reference's free $ g $, recorded condition taken as the truth | 0 | 0 | 24 |
| crux, two mistakes combined: $ g \equiv 1 $ and recorded condition taken as the truth | 0 | 0 | 24 |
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

**Runs** (2026-10-21, the verifier as uploaded; `runs.txt`). The controls were graded from WSL on a 4-thread
laptop while calibration and the profile scan ran in parallel. The reference took 1026 s for all six hidden
cohorts (171 s per cohort on average, against the 600-s limit per run). Every crux control fails through its
accuracy checks, none through a timeout. The independent comparator (a slow one-day-grid evidence
method with numerical gradients) took 1951 s for the six cohorts (325 s per cohort); a first grading while the machine
was fully loaded timed out on hidden_1, the largest cohort, and is recorded in `runs.txt`. Two verifier hardenings
came after the crux controls and the Harbor run: the log directory is root-only (0700) during pytest, and the per-run
temporary directories were renamed. On the final verifier the oracle scored 1 (405 s for six cohorts), the three
isolation probes 1 and the reward and answer-key exploits 0; the regeneration and isolation checks were repeated.
- **Exit-path isolation** passed on every path (ok, crash, no output, invalid JSON, timeout): no live runner
  process, file or IPC object was left, and output was used only on exit 0 (`isolation_check.txt`).
- **Regeneration** in the verifier image is byte for byte (see Source of the expected values).

**Harbor** (local Docker, run alongside the controls, before the two verifier hardenings above): oracle reward 1.0 with no exception
(24 min 12 s including `solve.sh` on the three development datasets); nop agent reward 0.0.

**Not run** (author's decision, credit limit): blind or model trials. Whether both pass5 models fail is
therefore not proven by trials; the evidence is the controls above. Not run (time): a refit of the 18 near-side and 24 far-side profile points with predicted margins of 8.2
units or more, and a determinism re-run of the reference.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows and table (`calibration_runs.jsonl`, `calibration_table.txt`), the
observed-information and profile-likelihood scans (`se_scan.jsonl`, `profile_scan.jsonl`), the measured facts
behind the instruction's bounds (`facts.txt`), the independent comparator (`discrete_comparator.py`), every
control's verifier result (`control_results.json`), the run records (`runs.txt`) and the exit-path isolation
check (`isolation_check.py`, `isolation_check.txt`).
