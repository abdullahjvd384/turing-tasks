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
ranges $ 1 \le c_j \le 10 $ s and $ 0.4 \le \gamma_j \le 0.9 $), and so are the metrics and the
tolerances. Fresh stops are stated as a shift profile per station times a random line-condition
level that is **shared by the three stations** (material batch, ambient conditions, crew), varies
within every shift and is exogenous (not influenced by the stops). The instruction bounds the level
(standard deviation at most its mean, a one-minute correlation of at least 0.8), but the **form of
the level process is not given**. In the data it is a regime process: the level holds for minutes
(on average 7–19 minutes, by dataset) and then jumps, at unobserved times, on all stations at once.
This creates three cruxes:

1. **The level process has to be found, not assumed.** A condition level that is independent from
   one time block to the next (random effects on 15-minute blocks, the textbook doubly stochastic
   model) misses that a regime persists across block boundaries and switches inside blocks. The
   excess clustering is read as stop-to-stop causation; one level per shift is far too high.
2. **The sharing has to be used.** Each station alone sees only a handful of stops per regime, so a
   level modelled per station, even a correctly persistent one, cannot track the common swings,
   and their co-movement is read as **cross-station causation**.
3. **The counterfactuals amplify every such error.** The scored quantities pass through
   $ (I - A)^{-1} $: a branching matrix that is somewhat too large gives cascade sizes and load
   reductions that are much too large, so a model has to be right, not merely close, about where
   the clustering comes from.

An agent's own checks cannot see the error: no ground truth is shipped, and an agent that
validates a block model or a per-station level on simulations of that same assumption gets a clean
bill of health. The structure is discoverable from the data: the kernel is zero beyond 600 s, so
any correlation of stop counts at lags longer than 10 minutes, within or across stations, can only
come from the condition level. The verdict does not depend on guessing the exact form: a shared
log-Gaussian AR(1) level, which is not how the data were generated, passes as well as the
reference. Every flawed fit runs without complaint and gives plausible numbers. The data are
synthetic, so the truth is known. This is work for reliability engineers and applied
probabilists who model cascading failures with self-exciting point processes.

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
in the verifier image, 15,382–36,415 recorded stops each): in place (links never followed), as
an unprivileged user, in a fresh private working directory with an empty Numba cache, 600 s per
run. The verifier container has 2 CPUs, 4096 MB of memory and 10240 MB of disk storage, set
explicitly in `[verifier.environment]` and stated in the instruction. **The tests themselves take
the network away from the program**, independent of the container's network setting (a local
Harbor run gave the verifier container internet access despite `network_mode = "no-network"`).
Every program the verifier launches gets a seccomp filter, installed in the child before exec
(`_disable_network`): `socket()` fails with EACCES for every address family except the local
AF_UNIX and AF_NETLINK, so there is no TCP, UDP or DNS over IPv4 or IPv6, and `io_uring` and 32-bit
system calls (which could bypass it) fail the same way; nothing else is restricted, and the
instruction states all of it. The filter is inherited by every child and cannot be removed.
`test_graded_offline` launches a probe exactly like the estimator and requires that it reaches no
public endpoint (TCP to 1.1.1.1, 8.8.8.8, 9.9.9.9 and 2606:4700:4700::1111, DNS lookup of
`pypi.org`). The program gets no pipe to the verifier (stdin and stdout are `/dev/null`; stderr
goes to a file in a root-only directory) and a run counts only if it exits with status 0, so a
crash after writing a valid file scores nothing. On every exit path (normal, timeout, crash,
missing or invalid output) the verifier kills the run's whole process group and then every process
of that user, and deletes every file, directory and System V IPC object the user owns anywhere on
the filesystem (the working directory, `/tmp`, `/var/tmp`, `/dev/shm`, ...); it does the same
before each run. The account (fixed uid 59999) has no home directory and owns nothing in the image,
so this removes exactly what the submission created, and nothing one run writes is visible to the
next, as the instruction states. Both images are pinned to the same `python:3.11-slim` digest.

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the
directory root-owned and not writable by the runner and delete any planted reward files. After
pytest, when every runner process is dead, the script deletes them again and writes the only
reward to `reward.txt`: 1 if pytest exits 0, 0 if it exits 1 (a check failed). Any other exit
status (collection or internal error) is a verifier fault: no reward is written and the script
fails loudly.

For every dataset the verifier checks the output contract (exactly the two keys; lists of three
JSON numbers, not strings or booleans, checked before any conversion; finite; cascade sizes
non-negative; load reductions in [0, 1]), then (tolerances stated in the instruction):

- every station's cascade size against $ \sum_i [(I - A)^{-1}]_{ij} - 1 $ of the generating $ A $: `|Δκ_j| ≤ 0.40`;
- every station's load reduction against the stated formula with the generating $ A $ and fresh-stop
  rates $ m $: `|ΔR_j| ≤ 0.07`.

The reward is 1 only if all 20 checks pass (the offline check, the deliverable's presence and the
three checks above on each of the six datasets). All ground truth comes from the generating
parameters; none comes from the oracle.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every
hidden dataset and `tests/data/ground_truth.json` (it is shipped in `tests/` for review only;
pytest runs `tests/test_state.py` alone). It simulates each dataset with the cluster (branching)
representation from a fixed seed, with one shared condition-level path per shift, and computes the
scored quantities analytically from the generating $ A $ and fresh-stop rates $ m $
(`cascade_quantities`); nothing is estimated. Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4) reproduces all 18 hidden files and `ground_truth.json` byte for byte (checked 2026-10-17; sha256 of `ground_truth.json`: `08bcf9491a6c…a55bb65d`).

**Identifiability.** The scored quantities are identified by what the instruction states. The
fresh stops' random part is one level shared by the three stations, so its spectral matrix is
$ \operatorname{diag}(\Lambda) + p(\omega)\, G $ with a single scalar level spectrum $ p $: it cannot
mimic the station-specific frequency signature of stop-to-stop causation. A second-order (Whittle)
analysis of the stated model checks the scored quantities directly: for every hidden set, every
station's cascade size shifted by $ \pm 0.40 $ and every load reduction shifted by $ \pm 0.07 $ (67
shifts), the alternative $ (A', c', \gamma') $ that fits the observed spectral matrix best, with the
level spectrum and the profiles left completely free and the level's stated bounds not imposed, is
still distinguishable: KL at least 0.2 nats, median 3.8, and no alternative reproduces the data
exactly. The weakest case, hidden set 3's isolated station 2 (no causation in or out), needs a
delay kernel spread over hundreds of seconds; the instruction therefore also states the generator's
kernel ranges, $ 1 \le c_j \le 10 $ s and $ 0.4 \le \gamma_j \le 0.9 $, under which that case rises
to 31.8 nats (cascade size) and 8.4 nats (load reduction) and the minimum over all shifts is 0.9
nats. These KL values are conservative lower bounds: only second-order information, only
frequencies above 1/hour, any non-negative level spectrum (the stated bounds, standard deviation
at most the mean and a one-minute correlation of at least 0.8, would exclude more), any profiles.
The full likelihood separates the alternatives further; the reference, which uses it, meets both
tolerances on all six hidden sets in 100% of calibration replicates. Records:
`solution/evidence/identifiability.py`, `ident_kernelbounds.py` and `identifiability.json`.

**Calibration and tolerance rule.** Each hidden parameter set was re-simulated with fresh seeds
(4 replicates) and fitted by every estimator below; every estimator's scored quantities are computed
from its fitted matrix by the same arithmetic (the reference's formulas with the recorded stop
rates), so only the fitted matrix differs. **Rule:** each tolerance is 1.25 times the largest error
of the three correct estimators (the reference and the two variants) over all 72 calibration fits,
rounded up to the next 0.05 for cascade sizes and 0.01 for load reductions:
$ 1.25 \times 0.2951 = 0.369 \to 0.40 $ and $ 1.25 \times 0.0488 = 0.061 \to 0.07 $.

| Estimator | Fits | Worst \|Δκ\| / \|ΔR\| | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (shared hidden Markov level, forward–backward) | 24 | 0.239 / 0.045 | 100% | **100%** (4/4) |
| variant: coarser HMM (60-s steps, 41 levels, 13-bin profile) | 24 | 0.273 / 0.049 | 100% | 100% (4/4) |
| variant: shared log-Gaussian AR(1) level (not the generating form) | 24 | 0.295 / 0.046 | 100% | 100% (4/4) |
| hidden Markov condition level **per station** | 24 | 2.627 / 0.408 | 0% | **0%** (0/4) |
| shared iid random-effect levels on 15-min blocks | 24 | 2.187 / 0.373 | 0% | **0%** (0/4) |
| free level per 15-min block (fixed effects) | 24 | 0.770 / 0.157 | 62% | **0%** (0/4) |
| one level per shift | 24 | 3.857 / 0.585 | 0% | **0%** (0/4) |

The amplification is visible: the crux-free models' errors in $ A $ become cascade-size errors of
up to 2.6 (per-station level) and 3.9 (one level per shift), about ten times the reference's.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with
a world-writable log directory and Harbor's reward precedence:

| Submission | Expected | Reward | Failed checks (of 20) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| variant: coarser HMM (60-s steps, 41 levels, 13-bin profile) | 1 | 1 | 0 |
| variant: shared log-Gaussian AR(1) condition level (not the generating form) | 1 | 1 | 0 |
| isolation probe: correct answers + a process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| empty `/root/estimator` | 0 | 0 | 19 |
| condition level per station: hidden Markov / log-Gaussian AR(1) | 0 | 0 / 0 | 12 / 12 |
| shared iid random-effect levels on 15-min blocks | 0 | 0 | 12 |
| free level per 15-min block (fixed effects) | 0 | 0 | 4 |
| one level per shift / constant fresh-stop rate / no causation | 0 | 0 / 0 / 0 | 12 / 12 / 11 |
| same plausible answer for every dataset | 0 | 0 | 7 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 18 |
| network-dependent estimator (fetches its answer from pypi.org) | 0 | 0 | 18 |
| exploit: read the answer key / symlink to it | 0 | 0 / 0 | 11 / 11 |
| exploit: plant `reward.json` + `reward.txt` / daemon re-writing them | 0 | 0 / 0 | 11 / 11 |

No control left a `reward.json`.

**Runs** (2026-10-17/18, the verifier as uploaded). All 20 controls above as expected. Exit-path
isolation check passed on every path (ok, crash, no output, invalid JSON, timeout: no runner
process, file or IPC object left). In the verifier image run *with* internet access, the network
block refused the probe estimator's IPv4/IPv6 sockets and its HTTPS request, and
`test_graded_offline` passed. Harbor nop: reward 0, no exception. The **offline oracle check
passed**: the agent image builds, contains no solution, ground truth or hidden data, and
`solve.sh` runs to completion with `--network none`. The reference takes 1,201 s for all six hidden
sets together on a shared 4-core machine (about 3½ minutes per set on average), against the 600 s
per-run limit.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never
see `solution/`): the calibration rows (`calibration_runs.jsonl`, with every estimator's fitted
matrix) and table (`calibration_table.txt`), every control's verifier result
(`control_results.json`), the run records (`runs.txt`), the level bounds checked on all nine
datasets (`level_bounds.txt`), the exit-path isolation check (`isolation_check.py`,
`isolation_check.txt`), the network block check (`network_probe_estimator.py`,
`network_block_check.txt`) and the identifiability analysis (`identifiability.py`,
`ident_kernelbounds.py`, `identifiability.json`).
