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

Every accuracy test calls the same function and then checks `|gamma - truth| <= {TG}` and
`|delta - truth| <= {TD}`, the values stated in the instruction. The reward is 1 only if all {NT} checks pass: the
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
for byte (checked 2026-10-24; sha256 of `ground_truth.json`: `{SHA}`).

**Identifiability.** Every object of unstated form has a disclosed restriction, and every generated dataset
satisfies each one with margin (`facts.txt`):
- **The latent component $ W $.** Stationary, mean 0, $ |W(t)| \le 3 $ (the data have at most {WMAX}), piecewise
  constant, keeping its value in every month with probability at least 0.92 whatever its past (the data have
  {STAYMIN} or more), independent of $ \alpha $ and the outreach and not influenced by the states. The stay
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
- **The person effects.** Law unspecified with all mass in $ [-6, 6] $ (the data use {AMIN} to {AMAX}). A person
  with $ \alpha $ near the bounds is (almost) always or never employed and carries no information on $ \gamma $; its
  contribution to $ \Delta $ is bounded by $ F'(\pm 6 + \dots) $, so mass at the extremes cannot move $ \Delta $.
- **Misreporting.** $ e_0, e_1 \le 0.05 $ (the data use {EMIN}-{EMAX}), independent across months given the
  true statuses. The verified months observe the true status exactly and at random, so they identify $ e_0 $ and
  $ e_1 $ directly (about {NVER} verified person-months per panel), and the reports of the other months are then a
  known noisy channel.
- **The initial condition** is stated (stationary given $ \alpha $), so the month-0 state carries no free nuisance.

**Profile-likelihood evidence on every shipped hidden file** (`profile_scan.jsonl`, `profile_table.txt`). For
$ \gamma $, the reference was refitted with $ \gamma $ held at truth $ \pm 0.10 $ and $ \pm 0.15 $, with every other
parameter maximised (EM, then the L-BFGS polish). For $ \Delta $, a functional, the profile was traced exactly by a
Lagrangian scan: maximising $ \ell(\theta) + \lambda \Delta(\theta) $ for $ \lambda = \pm 500 $ gives the
maximum likelihood among all models with $ \Delta = \Delta(\theta_\lambda) $. The criterion is a drop of 3.0 units
below the file's maximum (the reviewers' 2-df 95 % threshold). For $ \gamma $ the profile was evaluated exactly at truth
$ \pm 0.10 $ and $ \pm 0.15 $ on every file, and also at truth $ - 0.16 $ on hidden_4, where truth $ - 0.15 $
dropped by only {H4_015}. The smallest offset at which every file and side is at least 3.0 below the maximum is
{NEED_G} ({GAMMA_NOTE}). The profile is unimodal on every file (its drop grows monotonically away from the maximum at
the scanned offsets), so a side certified at 0.15 is certified at 0.16 too. For $ \Delta $, a quadratic with its vertex at the maximum through each side's Lagrangian point puts the
3.0-unit distance from the truth at no more than {NEED_D} ({WHERE_D}). For every file, therefore, the profile at
truth $ \pm $ tolerance is at least 3.0 units below the maximum, for both quantities.

**Calibration and tolerance rule.** The two correct estimators, the reference and the structurally independent
comparator, were each fitted to the five shipped hidden files ({CAL_N} fits, `calibration_runs.jsonl`,
`calibration_table.txt`; the comparator's estimates are those recorded by its verifier run). Fresh-seed replicates
were not run for the final version (time); the sampling spread they would measure is what the profile-likelihood
term (b) below bounds directly on each file.

**Tolerance rule.** Each tolerance is the smallest multiple of the grid (0.01 for $ \gamma $, 0.005 for $ \Delta $)
that is at least the larger of two numbers:
- (a) 1.25 x the worst absolute error of the two correct estimators over all {CAL_N} fits;
- (b) the identifiability need on the shipped files. For $ \gamma $ the profile is evaluated exactly at truth
  $ \pm 0.10 $ and $ \pm 0.15 $, and the need is the smallest of these offsets at which every file is at least 3.0
  units below its maximum on both sides. For $ \Delta $ it is the 3.0-unit distance read off the exact Lagrangian
  points (a quadratic with its vertex at the maximum).

| Quantity | worst error of the correct estimators | 1.25 x worst | identifiability need | tolerance |
|---|---|---|---|---|
| `gamma` | {WORST_G} | {A_G} | {NEED_G} | {TG} |
| `delta` | {WORST_D} | {A_D} | {NEED_D} | {TD} |

{RULE_NOTE}

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a
world-writable log directory and Harbor's reward precedence (`control_results.json`):

{TABLE}

{CTRL_SUMMARY}

Rows marked pending were still being graded when this README was built; every graded control is as expected and none left a `reward.json`.

**Runs** (`runs.txt`). Controls were graded from WSL on a 4-thread laptop, two verifier containers at a time, so
wall times are upper bounds. {RUN_SUMMARY}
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
