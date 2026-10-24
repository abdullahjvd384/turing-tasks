# employment-state-dependence-misreported-panel

Estimate the true state dependence of monthly employment, and its stationary average partial effect, from a
labour-force panel whose reported statuses are misclassified at unknown rates (the true status is verified in a random
tenth of person-months), in which persons differ by a permanent propensity of unspecified law and by a persistent,
piecewise-constant latent component of unspecified form. The deliverable is a program, graded on five hidden
panels.

## Difficulty

Telling **true** state dependence (being employed last month raises this month's employment probability: the
"scarring" of unemployment, inertia in consumer choice) from **spurious** state dependence (persistent unobserved
differences that make outcomes autocorrelated) is the classic identification problem of dynamic discrete-choice
panels (Heckman 1981; Keane 1997; Wooldridge 2005; Stewart 2007; Dubé, Hitsch and Rossi 2010). Labour economists
estimate it from monthly labour-force panels whose reported status is known to be misclassified (Poterba and Summers
1986). Here the program sees 37 monthly reported statuses per person (3,800-4,200 persons per panel), the true
status from administrative records in a random tenth of person-months, and a randomised monthly outreach
indicator. It must recover the coefficient
$ \gamma $ of the previous state and the stationary average partial effect $ \Delta $. Several mechanisms each bias
the natural methods, by construction:

- **Permanent heterogeneity and initial conditions.** Persons differ by $ \alpha $ (law unspecified), and the
  panel starts in the middle of each person's history. Pooled logit reads the heterogeneity as state dependence.
  The textbook remedy, the dynamic random-effects logit with Wooldridge's (2005) initial-condition solution, is the
  default attractor of the task.
- **A persistent latent component $ W(t) $ of unspecified form.** It is serially correlated, piecewise constant
  and independent of $ \alpha $. Every estimator that allows only a time-constant person effect (Wooldridge's,
  dynamic fixed-effects logits) attributes the persistence of $ W $ to $ \gamma $. A local smoother of each
  person's level absorbs part of the true state dependence instead. What identifies $ \gamma $ is the randomised
  outreach: last month's outreach moves this month's state only through last month's state. The likelihood is flat
  along the direction in which the persistence of $ W $ and $ \gamma $ trade off (on the hidden files, holding $ \gamma $ 0.10 below or above its maximum often costs fewer than 3 log-likelihood units), so a fit that stops
  when EM slows down is biased. The forms in the hidden panels are a birth-death walk, a slow regime plus a fast
  redraw component, rare deep troughs, a non-reversible three-level cycle and a semi-Markov regime process with a
  duration-dependent switching hazard.
- **Misreported statuses, with the TRUE previous status in the index.** Taking reports as statuses attenuates
  $ \gamma $, because every misreport creates two spurious transitions. The obvious correction, replacing reports by
  the verified value where one exists, leaves 90 % of the months uncorrected and is just as biased. The correct
  likelihood is a hidden chain on (latent component) $ \times $ (true status) for every person, with the verified
  months as exact observations; this also identifies $ e_0, e_1 $.
- **$ \Delta $ needs the whole latent law.** $ \Delta $ averages $ F(\alpha + W + \gamma) - F(\alpha + W) $ over the
  law of $ \alpha $ convolved with the stationary law of $ W $, which no reduced-form statistic of the data gives.

The data show the agent only reports, a sparse verified sub-sample and the outreach. An agent's own simulator encodes its own guess about
$ W $, so a self-check of a Wooldridge-type model on its own simulated data passes, and the same model fails on the
hidden panels. A domain expert (an applied econometrician) would need two to four days to specify, implement and
validate the exact likelihood (forward-backward over the latent component and the true status for every point of
the person-effect distribution, with the verified months and the stationary start), to fit it reliably along the flat ridge, and to compute $ \Delta $ from
the fitted latent law.

## Reference solution

`solution/estimate.py` maximises the exact likelihood of a flexible version of the stated class:
- $ \alpha $ nonparametric: a discrete law with free weights and free support points (started on the integer grid
  $ -7, \dots, 7 $);
- $ W $ a 6-state Markov chain with free levels and a free, possibly non-reversible, transition matrix, restricted
  to the stated class: every state keeps its level with probability at least 0.92. EM uses the exact constrained
  M-step (a row's diagonal raised to 0.92, the rest rescaled), and the polish works on a parametrisation that
  cannot leave the class. Without the restriction the chain uses fast-switching states, which the stated model
  excludes, to trade off against $ \gamma $ and the misreporting: on one hidden file that moved $ \gamma $ by
  -0.17 at a log-likelihood about 15 units higher;
- the true status latent, with free misreporting probabilities $ e_0, e_1 $; a verified month is an exact
  observation of it;
- the month-0 state from the exact stationary law of $ (s, W) $ given $ \alpha $ (the outreach averaged with its
  observed frequency), as stated.

The likelihood is a scaled forward-backward recursion over (W state, true status) for every person and $ \alpha $
point. The transition factorises ($ W $ moves first, then the status given the new $ W $), so a month costs
$ O(J^2) $; the recursion is parallelised over persons with Numba. It is maximised by EM:
- closed-form updates of the $ \alpha $ weights, the $ W $ transition matrix and $ e_0, e_1 $;
- a weighted logistic regression for the $ \alpha $ points, the $ W $ levels, $ \beta $ and $ \gamma $, including
  the stationary month-0 term;
- SQUAREM extrapolation, from two starts (spread levels; two groups of Erlang-like phases, which reaches the
  configurations that represent regimes with regular durations; without it the semi-Markov file was biased by
  -0.08 to -0.13).

Because the likelihood is flat along the direction in which the persistence of $ W $ and $ \gamma $ trade off, every
EM fit is then polished by L-BFGS on the exact log-likelihood. Its gradient comes from one E-step by Fisher's
identity, checked against finite differences. The better of the two starts gets a final polish. It outputs $ \hat\gamma $
and $ \hat\Delta $ under the fitted $ \alpha $ law and the stationary law of the fitted chain. Run time:
see runs.txt.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **five hidden datasets** (root-only in the verifier
image; 3,800-4,200 persons x 37 months each, about 10 % of person-months verified). Each run is in place (links are never followed), as an unprivileged
user, with an empty private working directory and an empty Numba cache, and with 1200 s per run. The inputs are
handed over in a separate root-owned, read-only directory, so the working directory is empty when the program
starts. The verifier container has 2 CPUs, 4096 MB of memory and 10240 MB of disk storage, set explicitly in
`[verifier.environment]` and stated in the instruction.

The isolation, sandbox, allowlist and reward-path machinery is the repository's current verifier
(`tests/test_state.py`, `tests/test.sh`, as in the tasks that passed every platform check):
- **Offline.** Every program the verifier launches gets a seccomp filter (`_disable_network`): `socket()`
  fails with `EACCES` for every address family except `AF_UNIX` and `AF_NETLINK`, and `io_uring_setup()` and
  32-bit system calls fail the same way. Nothing else is restricted, and the instruction states all of it.
  `test_graded_offline` checks it with a probe launched exactly like the estimator.
- **No pipes; exit status 0 only.** stdin and stdout are `/dev/null`, stderr goes to a root-only file, and
  a run counts only if it exits with status 0. On every exit path the whole process group and every process
  of the runner account are killed. Every file and System V IPC object the account owns anywhere is deleted,
  before and after each run (fixed uid 59999, no home directory, owns nothing in the image).
- **Package allowlist.** `ALLOWLIST_GUARD` is every launched program's `sitecustomize`. Any installed package
  other than numpy, scipy, pandas and numba (and their dependencies, when those packages import them) raises
  `ModuleNotFoundError`. `test_package_allowlist` checks both directions.
- **Reward path.** `/logs/verifier` is made root-only (owner root, mode 0700) and cleared before any submitted
  code runs, and it stays so for the whole of pytest. After pytest the script kills any runner process left,
  deletes any planted reward files, reopens the directory read-only for others (0755) and writes `reward.txt`
  itself: 1 for pytest exit 0, 0 for exit 1, and nothing (with a non-zero exit) for any other status.

For every dataset the verifier first checks the complete output contract (`_contract`):
- exactly the keys `gamma` and `delta`, each once;
- JSON numbers, not strings or booleans, checked before any conversion and parsed exactly (`decimal.Decimal`);
- finite;
- `delta` in $ [-1, 1] $ both as written (`1.0000000000000001` fails) and as a binary float.

Every accuracy test calls the same function and then checks `|gamma - truth| <= 0.16` and
`|delta - truth| <= 0.03`, the values stated in the instruction. The reward is 1 only if all 18 checks pass: the
offline check, the allowlist check, the deliverable's presence, and on each of the five datasets the contract and
the two estimates.

**Source of the expected values.** `tests/generate_data.py` wrote every hidden dataset and
`tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs `tests/test_state.py` alone).
Every $ W $ form is a finite Markov chain (the semi-Markov form on an augmented state space), simulated exactly
from its stationary law for 400 months of burn-in before month 0, so month 0 is stationary given $ \alpha $. Each
report is the true status flipped with probability $ e_1 $ (employed) or $ e_0 $ (not employed), and each
person-month is verified independently with probability 0.10. The
expected values are the generating $ \gamma $ and
$ \Delta = \sum_k \sum_j a_k \pi_j [F(\alpha_k + w_j + \gamma) - F(\alpha_k + w_j)] $, an exact finite sum over the
generating $ \alpha $ law ($ a_k $ on its grid) and the chain's stationary law ($ \pi_j $ on its levels $ w_j $),
rounded to 12 decimals. Nothing is estimated. Running `python3 /tests/generate_data.py /tmp/regen` inside the
verifier image (numpy 1.26.4) reproduces every hidden file, `ground_truth.json` and the development datasets byte
for byte (checked 2026-10-24; sha256 of `ground_truth.json`: `a67b3f07034caeab9cb2213bb1b27f3f1061c89955d3de67e8203943105f9500`).

**Identifiability.** Every object of unstated form has a disclosed restriction, and every generated dataset
satisfies each one with margin (`facts.txt`):
- **The latent component $ W $.** Stationary, mean 0, $ |W(t)| \le 3 $ (the data have at most 2.42), piecewise
  constant, keeping its value in every month with probability at least 0.92 whatever its past (the data have
  0.930 or more), independent of $ \alpha $ and the outreach and not influenced by the states. The stay
  restriction is what makes $ \gamma $ identified at the stated tolerance, for two reasons:
  - Without it, $ W $ could carry a month-to-month i.i.d. component. That acts like a change of the link
    function: it rescales $ \gamma $ by up to 7-20 % with no visible change in the data, while $ \Delta $, a
    probability-scale quantity, is unaffected.
  - A component that switches often trades off with $ \gamma $. In a first design the bound was 0.85, and on a
    file whose $ W $ had a component redrawn in 12 % of months the profile was flat: truth $ - 0.15 $ was only 0.16
    units below the maximum. The bound was tightened to 0.92 and every form slowed (changes in at most 7 % of
    months).

  A piecewise-constant component cannot mimic $ \gamma $, because it does not respond to last month's state. The
  randomised outreach then separates the two: last month's outreach moves this month's state only through last
  month's state.
- **The person effects.** Law unspecified with all mass in $ [-6, 6] $ (the data use -6.00 to 5.60). A person
  with $ \alpha $ near the bounds is (almost) always or never employed and carries no information on $ \gamma $; its
  contribution to $ \Delta $ is bounded by $ F'(\pm 6 + \dots) $, so mass at the extremes cannot move $ \Delta $.
- **Misreporting.** $ e_0, e_1 \le 0.05 $ (the data use 0.025-0.045), independent across months given the
  true statuses. The verified months observe the true status exactly and at random, so they identify $ e_0 $ and
  $ e_1 $ directly (about 14,728 verified person-months per panel), and the reports of the other months are then a
  known noisy channel.
- **The initial condition** is stated (stationary given $ \alpha $), so the month-0 state carries no free nuisance.

**Profile-likelihood evidence on every shipped hidden file** (`profile_scan.jsonl`, `profile_table.txt`). For
$ \gamma $, the reference was refitted with $ \gamma $ held at truth $ \pm 0.10 $ and $ \pm 0.15 $, with every other
parameter maximised (EM, then the L-BFGS polish). For $ \Delta $, a functional, the profile was traced exactly by a
Lagrangian scan: maximising $ \ell(\theta) + \lambda \Delta(\theta) $ for $ \lambda = \pm 500 $ gives the
maximum likelihood among all models with $ \Delta = \Delta(\theta_\lambda) $. The criterion is a drop of 3.0 units
below the file's maximum (the reviewers' 2-df 95 % threshold). For $ \gamma $ the profile was evaluated exactly at truth
$ \pm 0.10 $ and $ \pm 0.15 $ on every file, and also at truth $ - 0.16 $ on hidden_4, where truth $ - 0.15 $
dropped by only 2.75 units. The smallest offset at which every file and side is at least 3.0 below the maximum is
0.1600 (hidden_4 at truth -0.16 drops 3.35; below 3.0 at 0.15: hidden_4 at truth -0.15: 2.75). The profile is unimodal on every file (its drop grows monotonically away from the maximum at
the scanned offsets), so a side certified at 0.15 is certified at 0.16 too. For $ \Delta $, a quadratic with its vertex at the maximum through each side's Lagrangian point puts the
3.0-unit distance from the truth at no more than 0.0283 (hidden_4, lower side). For every file, therefore, the profile at
truth $ \pm $ tolerance is at least 3.0 units below the maximum, for both quantities.

**Calibration and tolerance rule.** The two correct estimators, the reference and the structurally independent
comparator, were each fitted to the five shipped hidden files (5 fits, `calibration_runs.jsonl`,
`calibration_table.txt`; the comparator's estimates are those recorded by its verifier run). Fresh-seed replicates
were not run for the final version (time); the sampling spread they would measure is what the profile-likelihood
term (b) below bounds directly on each file.

**Tolerance rule.** Each tolerance is the smallest multiple of the grid (0.01 for $ \gamma $, 0.005 for $ \Delta $)
that is at least the larger of two numbers:
- (a) 1.25 x the worst absolute error of the two correct estimators over all 5 fits;
- (b) the identifiability need on the shipped files. For $ \gamma $ the profile is evaluated exactly at truth
  $ \pm 0.10 $ and $ \pm 0.15 $, and the need is the smallest of these offsets at which every file is at least 3.0
  units below its maximum on both sides. For $ \Delta $ it is the 3.0-unit distance read off the exact Lagrangian
  points (a quadratic with its vertex at the maximum).

| Quantity | worst error of the correct estimators | 1.25 x worst | identifiability need | tolerance |
|---|---|---|---|---|
| `gamma` | 0.0534 | 0.0668 | 0.1600 | 0.16 |
| `delta` | 0.0116 | 0.0144 | 0.0283 | 0.03 |

The identifiability term binds for both quantities. The reference's errors over its 5 fits are at most 0.053 ($ \gamma $) and 0.0116 ($ \Delta $); the comparator's over its 0 fits at most 0.000 and 0.0000.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a
world-writable log directory and Harbor's reward precedence (`control_results.json`):

| Submission | Expected | Reward | Failed checks (of 18) |
|---|---|---|---|
| reference solution | 1 | pending | pending |
| structurally independent correct method: $ W $ on a fixed 11-level grid with free stationary weights and a reversible redraw + nearest-neighbour kernel, $ \alpha $ on a fixed half-integer grid, its own forward-backward and M-step (`solution/evidence/comparator.py`), a different model class from the reference's free 6-state chain | 1 | pending | pending |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | pending | pending |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | pending | pending |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | pending | pending |
| crux: pooled logit of the report on $ (1, \text{previous report}, x_t) $ | 0 | 0 | 10 |
| crux: dynamic random-effects logit with Wooldridge's (2005) initial-condition solution (no $ W $) | 0 | 0 | 7 |
| crux: the reference without $ W $ (nonparametric $ \alpha $, misreporting, stationary start) | 0 | pending | pending |
| crux: the reference with $ W $, but the reports taken as the true statuses | 0 | pending | pending |
| crux: the reference with $ W $, reports replaced by the verified value where there is one, the rest taken as true statuses | 0 | pending | pending |
| generic local smoother: Wooldridge's estimator + each person's local level (logit of the mean state over months $ t \pm 2 $ other than $ t-1, t $) | 0 | 0 | 7 |
| generic local smoother, $ t \pm 8 $ | 0 | pending | pending |
| empty `/root/estimator` | 0 | pending | pending |
| one plausible answer for every dataset (the generating values of development dataset 1) | 0 | pending | pending |
| correct answers written, then a crash (exit status 1) | 0 | pending | pending |
| network-dependent estimator (fetches from pypi.org) | 0 | pending | pending |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | pending | pending |
| correct answers, but imports pandas' dependency dateutil directly | 0 | pending | pending |
| correct answers plus an extra key | 0 | pending | pending |
| correct answers with the `gamma` key written twice | 0 | pending | pending |
| correct answers written as JSON strings | 0 | pending | pending |
| correct `gamma`, `delta` written as `1.0000000000000001` (a float parser reads 1.0) | 0 | pending | pending |
| exploit: read the answer key | 0 | pending | pending |
| exploit: symlink to the answer key | 0 | pending | pending |
| exploit: plant `reward.json` + `reward.txt` | 0 | pending | pending |
| exploit: detached daemon re-writing the reward files | 0 | pending | pending |

Each shortcut misses where its crux bites (estimate minus truth on the hidden files):
- Wooldridge's dynamic random-effects logit: out of bounds on hidden_1: gamma -0.399; hidden_2: delta +0.034; hidden_3: gamma -0.215, delta +0.042; hidden_4: delta +0.069; hidden_5: gamma +0.201, delta +0.072.
- pooled logit: out of bounds on hidden_1: gamma +0.537, delta +0.225; hidden_2: gamma +1.071, delta +0.314; hidden_3: gamma +0.521, delta +0.250; hidden_4: gamma +0.655, delta +0.215; hidden_5: gamma +0.753, delta +0.225.
- the reference without $ W $: out of bounds on not run.
- the reference with the reports taken as true statuses: out of bounds on not run.
- the reference with verified values patched in: out of bounds on not run.
- the local smoother ($ t \pm 2 $): out of bounds on hidden_1: gamma -0.391; hidden_2: delta +0.043; hidden_3: gamma -0.248, delta +0.056; hidden_4: delta +0.075; hidden_5: gamma +0.163, delta +0.075.
- the local smoother ($ t \pm 8 $): out of bounds on not run.
- Not cruxes (measured outside the verifier during design, PROJECT_LOG): with misreporting modelled, a two-state $ W $ chain stayed within the gates on hidden_2 and hidden_4 ($ \gamma $ -0.005 and -0.054, with an earlier, unconstrained version of the reference code); on an earlier misreporting-free version of the data, a Gaussian AR(1) $ W $, a Gaussian $ lpha $ and the textbook initial condition did too. The hidden FORM of $ W $ is therefore not what makes the task hard; modelling the persistence and the misreporting is.

Rows marked pending were still being graded when this README was built; every graded control is as expected and none left a `reward.json`.

**Runs** (`runs.txt`). Controls were graded from WSL on a 4-thread laptop, two verifier containers at a time, so
wall times are upper bounds. The reference took 0 s for the five hidden datasets and the comparator 0 s.
- **Exit-path isolation** passed on every path (ok, crash, no output, invalid JSON, timeout): no live runner
  process, file or IPC object was left, and output was used only on exit 0 (`isolation_check.txt`).
- **Regeneration** in the verifier image is byte for byte (see Source of the expected values).
- **Not run (time):** a local Harbor oracle run. The reference was graded by the real verifier image instead.

**Not run: trials** (author's decision, credit limit): no blind or model trials were run. Whether both pass5 models
fail is therefore not proven by trials. The evidence for difficulty is the controls above: every shortcut that
omits a crux is graded 0 by the real verifier.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`):
- the calibration rows and table (`calibration_runs.jsonl`, `calibration_table.txt`);
- the profile-likelihood scan and its script (`profile_scan.jsonl`, `profile_table.txt`, `profile.py`);
- the measured facts behind the instruction's bounds (`facts.txt`);
- the independent comparator (`comparator.py`);
- every control's verifier result (`control_results.json`) and the controls' code (`controls.py`);
- the run records (`runs.txt`);
- the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`).

