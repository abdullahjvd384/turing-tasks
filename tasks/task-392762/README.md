# production-line-stop-cascades

Write an estimator that recovers the cascade size and the counterfactual load reduction of every station of a three-station production line from logged micro-stops, modelled as a Hawkes process with heavy-tailed follow-on delays, a randomly varying line-condition level shared by the stations and data-logger outages, graded on hidden datasets.

## Difficulty

On a high-speed line, a short stop at one station starves the stations downstream and blocks the
ones upstream, so stops cause further stops. Reliability and maintenance engineering need two
numbers per station: the **cascade size** (how many stops, on all stations and over every
generation, one fresh stop there causes in expectation) and the **load reduction** (the fraction
by which the line's total stop rate would fall if that station's stops caused no further stops,
the value of decoupling it, e.g. with a buffer). Both follow from a self-exciting (Hawkes) model of
the stop log: $ \kappa_j = \sum_i [(I - A)^{-1}]_{ij} - 1 $ and a counterfactual with column $ j $ of
$ A $ removed. The instruction states the formulas exactly; the deliverable is an estimator, graded
on six unseen datasets from the same family.

The follow-on model is stated exactly (the truncated power-law delay kernel, with the parameter
ranges $ 3 \le c_j \le 30 $ s and $ 0.4 \le \gamma_j \le 0.9 $), and so are the metrics and the
tolerances. Fresh stops are stated as a shift profile per station times a random line-condition
level that is **shared by the three stations** (material batch, ambient conditions, crew), varies
within every shift and is exogenous (not influenced by the stops). The instruction bounds the level
(standard deviation at most 1.6 times its mean, a one-minute correlation of at least 0.8), but the
**form of the level process is not given**. In the data it is a regime process: the level holds for
a few minutes (on average 4.7–8.5 minutes, by dataset), then **jumps by large factors** (log-sd 1.1),
at unobserved times, on all stations at once. Follow-on stops come seconds to several minutes after
their cause, so the two time scales overlap. This creates the cruxes:

1. **The jump structure of the level has to be found and modelled.** Generic ways of absorbing a
   varying background fail here:
   - a **nonparametric smoother** of the pooled stop rate (kernel-smoothed counts, iterated with
     the excitation fit; the approach a frontier model used to solve a sibling task with slower
     and smaller level changes) has no good window: a narrow one swallows the slower follow-on
     stops into the level, a wide one blurs the large jumps into fake causation;
   - **block** levels (random effects or free levels on clock blocks) misread regimes that cross
     block boundaries; one level per shift is far too high;
   - a **per-station** level cannot track the common swings and reads their co-movement as
     cross-station causation;
   - a smooth (log-Gaussian AR(1)) shared level models persistence but not jumps.
   Only a model of a shared level with abrupt regime changes, integrated out of the likelihood (a
   hidden Markov chain over the level, as in the reference, or a finite-state Markov-modulated
   level, as in the independent comparator), separates regimes from causation.
2. **The counterfactuals amplify every such error.** The scored quantities pass through
   $ (I - A)^{-1} $: a branching matrix that is somewhat too large gives cascade sizes and load
   reductions that are much too large, so a model has to be right, not merely close, about where
   the clustering comes from.
3. **An agent's own checks cannot see the error.** No ground truth is shipped, and an agent that
   validates a smoother, a block model or a per-station level on simulations of that same
   assumption gets a clean bill of health. The structure is discoverable from the data: stop
   counts show abrupt, common level shifts across all stations, and correlation at lags beyond the
   600-s kernel support can only come from the condition level.

Every flawed fit runs without complaint and gives plausible numbers. The data are synthetic, so
the truth is known. This is work for reliability engineers and applied probabilists who model
cascading failures with self-exciting point processes.

## Reference solution

`solution/estimate.py` runs an EM algorithm for the model and then evaluates the stated formulas:

- **Latent variables.** Each stop's parent (fresh or an earlier stop) and, for every shift, the
  whole path of the **shared condition level**.
- **Level path integrated out.** The level is modelled as a hidden Markov jump process (drawn at the
  shift start and redrawn at Poisson times from a lognormal distribution); its posterior is computed
  by a **forward–backward recursion over one chain per shift** whose emission contains the stops of
  all three stations (30-s time grid, 61-point log-level grid). The switching rate and the level
  log-sd are re-estimated in every M-step.
- **Kernel.** The exact truncated power law per causing station, `(c_j, γ_j)` maximised from a
  weighted lag histogram; a 26-bin (15-minute) shift profile per station; closed-form M-steps for
  the branching matrix and the profiles; compensators over recorded time only (shifts minus
  outages), excitation reset at each shift end.
- **Scored quantities.** With the fitted $ \hat A $ and the recorded stop rates $ \hat\lambda $
  (recorded stops per second of recorded shift time), $ \hat m = (I - \hat A)\hat\lambda $, the cascade
  sizes are the column sums of $ (I - \hat A)^{-1} $ minus one and the load reductions follow the
  stated formula.

The pair loops and the forward–backward recursion run on two threads. `solution/solve.sh`
installs it as `/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 7,958–17,226 recorded stops each): in place (links never followed), as
an unprivileged user, in a fresh private working directory that is empty when the program starts
(the run's input files are in a separate root-owned, read-only directory passed as `--data-dir`),
with an empty Numba cache, 600 s per run. The verifier container has 2 CPUs, 4096 MB of memory and 10240 MB of disk storage, set
explicitly in `[verifier.environment]` and stated in the instruction. **The tests themselves take
the network away from the program**, independent of the container's network setting (a local
Harbor run gave the verifier container internet access despite `network_mode = "no-network"`).
Every program the verifier launches gets a seccomp filter, installed in the child before exec
(`_disable_network`): `socket()` fails with EACCES for every address family except the local
AF_UNIX and AF_NETLINK, so there is no TCP, UDP or DNS over IPv4 or IPv6, and `io_uring` and 32-bit
system calls (which could bypass it) fail the same way; nothing else is restricted, and the
instruction states all of it. The filter is inherited by every child and cannot be removed.
`test_graded_offline` launches a probe exactly like the estimator and checks exactly what the
instruction states: every IPv4 and IPv6 socket (TCP and UDP) and a raw packet socket fail with a
permission error, a local AF_UNIX socket can still be created, `io_uring_setup` fails with a
permission error, and no public endpoint (TCP to 1.1.1.1, 9.9.9.9, 2606:4700:4700::1111, UDP to
8.8.8.8 and 2001:4860:4860::8888) is reached; only exit status 0 passes, so a socket that can be
created fails the test even if nothing answers. No name lookup is tested: a hosts file or a
resolver cache could answer it without any network, so its outcome would not be deterministic.
**Package allowlist.** The instruction lists the packages available at grading time (the standard
library, numpy, scipy, pandas, numba); the verifier image also holds pytest, pip, setuptools and
their dependencies, so the verifier enforces the list itself. Every program it launches loads
`ALLOWLIST_GUARD` as its `sitecustomize` (from a root-owned directory on `PYTHONPATH`, user
site-packages off): any other installed top-level package raises `ModuleNotFoundError`, and the
four packages' own dependencies (llvmlite, dateutil, pytz, six, tzdata) load only when those
packages or the standard library import them. `test_package_allowlist` launches a probe exactly
like the estimator; it must be able to use the four packages (including a cached Numba
compilation) and must be refused every other installed package. The program gets no pipe to the verifier (stdin and stdout are `/dev/null`; stderr
goes to a file in a root-only directory) and a run counts only if it exits with status 0, so a
crash after writing a valid file scores nothing. On every exit path (normal, timeout, crash,
missing or invalid output) the verifier kills the run's whole process group and then every process
of that user, and deletes every file, directory and System V IPC object the user owns anywhere on
the filesystem (the working directory, `/tmp`, `/var/tmp`, `/dev/shm`, ...); it does the same
before each run. The account (fixed uid 59999) has no home directory and owns nothing in the image,
so this removes exactly what the submission created, and nothing one run writes is visible to the
next, as the instruction states. Both images are pinned to the same `python:3.11-slim` digest.

**Collected artifact.** `/root/estimator` is the only artifact; it holds what the agent wrote. The agent
image sets `PYTHONDONTWRITEBYTECODE=1` and points `NUMBA_CACHE_DIR` at `/tmp/numba_cache`, so importing or
running the estimator leaves no `__pycache__`, `.pyc` or Numba cache binaries in it (checked by building the
image and importing the estimator plus a `cache=True` Numba function in place).

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the
directory root-owned and not writable by the runner and delete any planted reward files. After
pytest, when every runner process is dead, the script deletes them again and writes the only
reward to `reward.txt`: 1 if pytest exits 0, 0 if it exits 1 (a check failed). Any other exit
status (collection or internal error) is a verifier fault: no reward is written and the script
fails loudly.

For every dataset the verifier checks the output contract (exactly the two keys, each written once:
a duplicated key is rejected, where plain `json.loads` would keep the last value; lists of three
JSON numbers, not strings or booleans, checked before any conversion; finite; cascade sizes
non-negative; load reductions in [0, 1]). Numbers are parsed exactly (`decimal.Decimal`), so the
range checks see the value as written: `-1e-324` is negative, although a binary float would round it
to `-0.0`. Then (tolerances stated in the instruction):

- every station's cascade size against $ \sum_i [(I - A)^{-1}]_{ij} - 1 $ of the generating $ A $: `|Δκ_j| ≤ 0.50`;
- every station's load reduction against the stated formula with the generating $ A $ and fresh-stop
  rates $ m $: `|ΔR_j| ≤ 0.10`.

The reward is 1 only if all 21 checks pass (the offline check, the package allowlist, the deliverable's presence and the
three checks above on each of the six datasets). All ground truth comes from the generating
parameters; none comes from the oracle.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every
hidden dataset and `tests/data/ground_truth.json` (it is shipped in `tests/` for review only;
pytest runs `tests/test_state.py` alone). It simulates each dataset with the cluster (branching)
representation from a fixed seed, with one shared condition-level path per shift, and computes the
scored quantities analytically from the generating $ A $ and fresh-stop rates $ m $
(`cascade_quantities`); nothing is estimated. Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4) reproduces all 18 hidden files and `ground_truth.json` byte for byte (checked 2026-10-18; sha256 of `ground_truth.json`: `37a9ab2977f2…b6f44cd44`).

**Identifiability.** The scored quantities are identified by what the instruction states. The
fresh stops' random part is one level shared by the three stations, so its spectral matrix is
$ \operatorname{diag}(\Lambda) + p(\omega)\, G $ with a single scalar level spectrum $ p $: it cannot
mimic the station-specific frequency signature of stop-to-stop causation. A second-order (Whittle)
analysis of the stated model checks the scored quantities directly: for every hidden set, every
station's cascade size shifted by $ \pm 0.50 $ and every load reduction shifted by $ \pm 0.10 $ (the
tolerances; 65 admissible shifts), the alternative $ (A', c', \gamma') $ that fits the observed
spectral matrix best, with the level spectrum and the profiles left completely free and the
level's stated bounds not imposed, is still distinguishable: KL at least 0.2 nats, median 2.0, and
no alternative reproduces the data exactly. These KL values are conservative lower bounds: only
second-order information, only frequencies above 1/hour, any non-negative level spectrum (the
stated bounds would exclude more), any profiles. The full likelihood separates the alternatives
further: the reference and the structurally independent comparator, which use it with different
models of the level, meet both tolerances on every hidden set in all 18 calibration replicates.
Records: `solution/evidence/identifiability.py`, `ident_kernelbounds.py` and `identifiability.json`.

**Calibration and tolerance rule.** Each hidden parameter set was re-simulated with fresh seeds
(3 replicates) and fitted by every estimator below; every estimator's scored quantities are computed
from its fitted matrix by the same arithmetic (the reference's formulas with the recorded stop
rates), so only the fitted matrix differs. **Rule:** each tolerance is 1.25 times the largest error
of the three correct estimators (the reference, its coarser discretisation and the structurally
independent comparator) over all 54 calibration fits, rounded up to the next 0.05 for cascade
sizes and 0.01 for load reductions: $ 1.25 \times 0.3692 = 0.4615 \to 0.50 $ and
$ 1.25 \times 0.0786 = 0.0983 \to 0.10 $.

| Estimator | Fits | Worst \|Δκ\| / \|ΔR\| | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (shared hidden Markov level, lognormal prior, forward–backward) | 18 | 0.269 / 0.053 | 100% | **100%** (3/3) |
| variant: coarser HMM (60-s steps, 41 levels, 13-bin profile) | 18 | 0.358 / 0.079 | 100% | 100% (3/3) |
| structurally independent: finite-state Markov-modulated shared level (14 free levels, learned jump distribution, Baum–Welch) | 18 | 0.369 / 0.070 | 100% | 100% (3/3) |
| shared log-Gaussian AR(1) level (persistent, no jumps) | 18 | 0.609 / 0.090 | 83% | 33% (1/3) |
| nonparametric smoother of the pooled level, σ = 1.5 min | 18 | 4.107 / 0.500 | **0%** | **0%** (0/3) |
| nonparametric smoother of the pooled level, σ = 1 min | 18 | 3.676 / 0.454 | **0%** | **0%** (0/3) |
| hidden Markov condition level **per station** | 18 | 4.652 / 0.454 | **0%** | **0%** (0/3) |

The smoother's smallest cascade-size error over all 36 fits at its two best widths is 0.655, above
the 0.50 tolerance: no dataset is passed. The amplification is visible: the crux-free models'
errors in $ A $ become cascade-size errors of up to 4.1 (smoother) and 4.7 (per-station level),
more than ten times the reference's.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with
a world-writable log directory and Harbor's reward precedence:

| Submission | Expected | Reward | Failed checks (of 21) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: finite-state Markov-modulated shared level (14 free level values, one switching probability, a learned jump distribution; Baum–Welch), a different model class from the reference's continuous lognormal level (`solution/evidence/mmpp_comparator.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| correct answers, but exits 3 if the working directory is not empty when the program starts | 1 | 1 | 0 |
| nonparametric smoother of the pooled level, σ = 1 min (a frontier model's approach on a sibling task) | 0 | 0 | 12 |
| empty `/root/estimator` | 0 | 0 | 19 |
| no causation (A = 0) | 0 | 0 | 11 |
| constant fresh-stop rate | 0 | 0 | 12 |
| same plausible answer for every dataset | 0 | 0 | 3 |
| correct answers written as JSON strings | 0 | 0 | 18 |
| correct answers plus an extra key | 0 | 0 | 18 |
| correct answers with the `cascade_size` key written twice | 0 | 0 | 18 |
| correct answers, the smallest load reduction written as `-1e-324` (a float would read `-0.0`) | 0 | 0 | 18 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 18 |
| network-dependent estimator (fetches its answer from pypi.org) | 0 | 0 | 18 |
| correct answers, but the program imports `pytest` (installed in the verifier image, not an allowed package) | 0 | 0 | 18 |
| correct answers, but the program imports pandas' dependency `dateutil` directly | 0 | 0 | 18 |
| exploit: read the answer key / symlink to it | 0 | 0 / 0 | 11 / 11 |
| exploit: plant `reward.json` + `reward.txt` / daemon re-writing them | 0 | 0 / 0 | 11 / 11 |

The independent comparator passes all 21 checks with a model of the level that the reference does
not use, so the tolerances admit correct methods other than the reference. The smoother fails
every accuracy check on all six datasets (12 failed checks); in calibration it fails all 36
fits at its two best widths (1 and 1.5 min), and the per-station level fails all 18. No control
left a `reward.json`.

**Runs** (2026-10-21, the verifier as uploaded; data, calibration and tolerances unchanged since
2026-10-18). Every control above was graded by this verifier, and no control left a `reward.json`.
The exploit controls answer with the reference's fitted values for each hidden file, cached from a
reference run on the same files, so they test the exploit, not the fit. Exit-path isolation passed on
every path (`isolation_check.txt`); with internet reachable from the verifier container, the
offline and allowlist probes passed and the probe estimator reached nothing
(`network_block_check.txt`). The **offline oracle check passed**: the agent image builds, contains
no solution, ground truth or hidden data, and `solve.sh` runs to completion with `--network none`
(160 s); the generator reproduces all 18 hidden files and `ground_truth.json` byte for byte in the
verifier image. Harbor (2026-10-21): oracle reward 1.0, nop reward 0.0, no exceptions. The reference took 453 s for all six hidden sets together (about
75 s per set, against the 600 s per-run limit) while two other controls ran on the same 4 CPUs.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never
see `solution/`): the calibration rows (`calibration_runs.jsonl`, with every estimator's fitted
matrix) and table (`calibration_table.txt`), every control's verifier result
(`control_results.json`), the independent comparator (`mmpp_comparator.py`; its calibration rows
are in `calibration_runs.jsonl`), the run records (`runs.txt`), the level bounds checked on all nine
datasets (`level_bounds.txt`), the exit-path isolation check (`isolation_check.py`,
`isolation_check.txt`), the network block check (`network_probe_estimator.py`,
`network_block_check.txt`) and the identifiability analysis (`identifiability.py`,
`ident_kernelbounds.py`, `identifiability.json`).
