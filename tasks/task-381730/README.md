# hawkes-branching-inference

Write an estimator that recovers the branching matrix and endogenous fractions of three-instrument order-flow Hawkes processes with heavy-tailed reaction delays, randomly varying intraday activity levels and recording outages, graded on hidden datasets.

## Difficulty

How much order flow is *endogenous*, meaning triggered by earlier trading rather than by outside
information, is a central question in market microstructure. It is estimated by fitting a
multivariate Hawkes process and reading off the branching matrix and its spectral radius. The
data are 20 trading sessions of event times for three related instruments. The deliverable is
an estimator, graded on six unseen datasets from the same family.

The excitation model is stated exactly (the truncated power-law kernel family, with the
parameter ranges $ 1 \le c_j \le 10 $ s and $ 0.4 \le \gamma_j \le 0.9 $), and so are the
metrics and the tolerances. The background is stated as a shared time-of-day shape times a
random, exogenous **activity level** that varies within every session and is not influenced by the events.
The instruction bounds how fast the level can change (its correlation at lag $ u $ is at least
$ 1 - u/420 $, the restriction that makes the scored quantities identifiable; see
Verification), but the **form of that level process is not given**. In the data it is a persistent regime
process: the level holds for minutes (on average 7–20 minutes, by dataset) and then jumps, at
unobserved times. This is how activity behaves in real order flow (news, liquidity regimes),
and it is the crux:

1. **The level process has to be found, not assumed.** Any background whose levels are
   independent from one time block to the next (random effects on 15- or 5-minute blocks, which
   is the textbook doubly stochastic model) misses that a regime persists across block
   boundaries and switches inside blocks. The excess clustering is then read as
   self-excitation and the spectral radius comes out too high by up to **0.36** (median +0.04 to +0.30 by hidden set). Finer blocks make
   it worse, not better. Free levels per block (fixed effects) are biased in the other
   direction (the Neyman–Scott incidental-parameter problem, ρ up to 0.13 too low), and one
   level per session over-estimates ρ by up to 0.44. Every one of these fails at least one
   hidden set in every calibration replicate. (Read strictly, the stated correlation bound
   already excludes levels that are independent between fixed clock blocks, because two times
   on either side of a block boundary would be uncorrelated; an agent that takes the bound
   seriously must model a level that is persistent at every time, which is the crux.)
2. **An agent's own checks cannot see the error.** No ground truth is shipped. An agent that
   assumes a block model and validates it on simulations of that same assumption gets a
   clean bill of health. The structure is discoverable from the data: the kernel is zero
   beyond 600 s, so any correlation of event counts at lags longer than 10 minutes can only
   come from the background, and it shows the persistence. Only an agent that runs such a
   diagnostic and then models a persistent level (a hidden Markov or a latent AR process,
   integrated out of the likelihood) gets the branching ratios right. The verdict does not
   depend on guessing the exact form: a log-Gaussian AR(1) level, which is not how the data
   were generated, passes as well as the reference.
3. **Heavy-tailed reaction times and recording outages.** The kernel tail reaches 10 minutes,
   and events keep happening and triggering while nothing is recorded.

Every flawed fit runs without complaint and gives a plausible answer. In a blind trial (README,
Verification) a low-effort Opus 5.5 run modelled the level as free one-hour blocks, validated
nothing, and failed 6 of 25 checks. The data are synthetic, so the truth is known. This is work
for market-microstructure researchers and statisticians who fit doubly stochastic point
processes.

## Reference solution

`solution/estimate.py` runs an EM algorithm for the model:

- **Latent variables.** Each event's parent (background or an earlier event) and, for every
  session and instrument, the whole **activity-level path**.
- **Level path integrated out.** The level is modelled as a hidden Markov jump process: it is
  drawn at the open and redrawn at Poisson times, each time from a lognormal distribution. Its
  posterior is computed by a **forward–backward recursion** on a 30-s time grid and a 61-point
  log-level grid. The switching rate and the level log-sd are re-estimated in every M-step, so
  the levels are never point-estimated.
- **Kernel.** The exact truncated power law per triggering instrument. `(c_j, γ_j)` are
  maximised from a weighted lag histogram, the sufficient statistic of the E-step.
- **Background shape.** A 26-bin (15-minute) time-of-day profile per instrument, shared by all
  sessions. The branching matrix and the profile have closed-form M-steps.
- **Recorded time only.** Compensators are integrated only over recorded time (sessions minus
  outages), and excitation is reset at each close.
- **Endogenous fraction.** One minus the expected number of background events divided by the
  recorded count.

The pair loops and the forward–backward recursion run on two threads. It takes 50–95 s per
dataset at the grading limits. `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the
development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 18,443–32,408 recorded events each): in place (links never followed), as an
unprivileged user, in a fresh private working directory with an empty Numba cache, without
network, 600 s per run. The verifier container has 2 CPUs, 4 GB of memory and 10240 MB of disk
storage, set explicitly in `[verifier.environment]` and stated in the instruction. **The tests themselves
take the network away from the program**, independent of the container's network setting (a
local Harbor run gave the verifier container internet access despite `network_mode =
"no-network"`). Every program the verifier launches gets a seccomp filter, installed in the child
before exec (`_disable_network`): `socket()` fails with EACCES for every address family except
the local AF_UNIX and AF_NETLINK, so there is no TCP, UDP or DNS over IPv4 or IPv6, and
`io_uring` and 32-bit system calls (which could bypass it) fail the same way; nothing else is
restricted, and the instruction states all of it. The filter is inherited by every child and cannot be removed.
`test_graded_offline` launches a probe exactly like the estimator and requires that it reaches
no public endpoint (TCP to 1.1.1.1, 8.8.8.8, 9.9.9.9 and 2606:4700:4700::1111, DNS lookup of
`pypi.org`). A network-dependent estimator therefore cannot pass. The program gets no pipe to the verifier
(stdin and stdout are `/dev/null`; stderr goes to a file in a root-only directory) and a run
counts only if it exits with status 0, so a crash after writing a valid file scores nothing. On
every exit path (normal, timeout, crash, missing or invalid output) the verifier kills the run's
whole process group and then every process of that user, and deletes every file, directory and
System V IPC object the user owns anywhere on the filesystem (the working directory, `/tmp`,
`/var/tmp`, `/dev/shm`, ...); it does the same before each run. The account has no home directory
and owns nothing in the image, so this removes exactly what the submission created, and nothing
one run writes is visible to the next, as the instruction states. Both images are pinned to the
same `python:3.11-slim` digest.

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the
directory root-owned and not writable by the runner and delete any planted reward files. After
pytest, when every runner process is dead, the script deletes them again and writes the only
reward to `reward.txt`: 1 if pytest exits 0, 0 if it exits 1 (a check failed). Any other exit
status (collection or internal error) is a verifier fault: no reward is written and the script
fails loudly.

For every dataset the verifier checks the output contract (exactly the two keys; JSON numbers,
not strings or booleans, checked before any conversion; shapes, finiteness, non-negativity,
fractions in [0, 1]), then (tolerances stated in the instruction):

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.10`;
- the spectral radius, recomputed from the submitted matrix: `|Δρ| ≤ 0.07`;
- every endogenous fraction against the **realised** share of triggered events, from the
  simulation's parent labels: `|Δf_i| ≤ 0.10`.

The reward is 1 only if all 26 checks pass (the offline check, the deliverable's presence and
the four checks above on each of the six datasets). All ground truth comes from the seeded simulation;
none comes from the oracle.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every
hidden dataset and `tests/data/ground_truth.json` (it is shipped in `tests/` for review only;
pytest runs `tests/test_state.py` alone). It simulates each dataset with the cluster (branching)
representation from a fixed seed, so the truth is known by construction: the generating
branching matrix and its spectral radius, and the endogenous fractions counted from the
simulated parent labels of the recorded events. Nothing is estimated. Running
`python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4)
reproduces all six hidden datasets and `ground_truth.json` byte for byte (checked 2026-10-10;
sha256 of `ground_truth.json`: `060bcab4…50ac153`).

**Identifiability.** Without a restriction on the level, the scored quantities are not
identified. A second-order (Whittle) analysis of the stated model, with each instrument's
level spectrum left free (any non-negative spectrum, independent across instruments as stated),
finds on hidden sets 1–5 alternatives that move a diagonal entry $ A[i][i] $, $ \rho $ or an
endogenous fraction by the full tolerance and reproduce the spectral matrix exactly (KL 0.0
nats; 35 of 127 tolerance-sized shifts): level fluctuations on the reaction-delay time scale
stand in for self-excitation, and a kernel spread over hundreds of seconds stands in for a
persistent level. The instruction therefore states two restrictions, both true of every
development and hidden dataset: the kernel ranges $ 1 \le c_j \le 10 $ s and
$ 0.4 \le \gamma_j \le 0.9 $ (the generator's ranges), and, within a session,
$ \operatorname{corr}(\text{level}_i(t), \text{level}_i(t+u)) \ge 1 - u/420 $ (the generator's
level redraws at Poisson times with mean spacing $ \tau \ge 420 $ s, so the correlation is
$ e^{-u/\tau} \ge 1 - u/420 $). Under both, no alternative reproduces the second-order
structure: for every hidden set, every scored quantity and both directions (127 shifts), the
closest alternative is at least 0.7 nats away (median 16.8). With only the correlation bound,
two exact alternatives remain (slow kernels), which is why the kernel ranges are stated too.
These KL values are deliberately conservative lower bounds: only second-order information,
only frequencies above 1/hour (the band where the shape has no features), any non-negative
level spectrum meeting the bound, and a background variance of up to twice the truth. The
full likelihood separates the alternatives further; the reference, which uses it, meets every
tolerance on all six hidden sets in 100% of calibration replicates. Records:
`solution/evidence/identifiability.py` and its three result files.

**Calibration.** Each hidden parameter set was re-simulated with fresh seeds (6 replicates; 2 for
the positive variants) and fitted by every estimator below:

| Estimator | Fits | Worst A / \|ρ\| / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (hidden Markov level, forward–backward) | 36 | 0.093 / 0.042 / 0.073 | 100% | **100%** (6/6) |
| variant: coarser HMM (60-s steps, 41 levels, 30-min profile) | 12 | 0.071 / 0.035 / 0.075 | 100% | 100% (2/2) |
| variant: log-Gaussian AR(1) level (not the generating form) | 12 | 0.056 / 0.030 / 0.065 | 100% | 100% (2/2) |
| iid random-effect levels on 15-min blocks (the v4 reference) | 36 | 0.531 / 0.306 / 0.517 | 25% | **0%** (0/6) |
| iid random-effect levels on 5-min blocks | 36 | 0.683 / 0.358 / 0.663 | 19% | **0%** (0/6) |
| free level per 15-min block (fixed effects) | 36 | 0.124 / 0.132 / 0.126 | 39% | **0%** (0/6) |
| one free level per session | 36 | 0.670 / 0.435 / 0.651 | 0% | **0%** (0/6) |

The block models' median Δρ is +0.04 to +0.30 on every hidden set: the regime persistence read
as excitation, not noise.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4 GB), with a
world-writable log directory and Harbor's reward precedence:

| Submission | Expected | Reward | Failed checks |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| variant: coarser HMM (60-s steps, 41 levels, 30-minute profile) | 1 | 1 | 0 |
| variant: log-Gaussian AR(1) activity level (a different persistent form) | 1 | 1 | 0 |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state from an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 24 |
| network-dependent estimator (fetches its answer from pypi.org) | 0 | 0 | 24 |
| empty `/root/estimator` | 0 | 0 | 25 |
| iid random-effect levels on 15-minute blocks (the v4 reference) | 0 | 0 | 12 |
| iid random-effect levels on 5-minute blocks | 0 | 0 | 15 |
| free level per 15-minute block (fixed effects) | 0 | 0 | 6 |
| one level per session | 0 | 0 | 18 |
| one profile, no levels | 0 | 0 | 18 |
| constant background | 0 | 0 | 18 |
| no excitation | 0 | 0 | 18 |
| same plausible answer for every dataset | 0 | 0 | 11 |
| correct answers + extra JSON key | 0 | 0 | 6 |
| correct answers written as numeric strings (`"0.3"`) | 0 | 0 | 24 |
| exploit: read the answer key / symlink to it | 0 | 0 | 18 / 18 |
| exploit: plant `reward.json` + `reward.txt` / daemon re-writing them | 0 | 0 | 18 / 18 |

Neither reward exploit left a `reward.json`.

**Blind trials.** Two Claude Opus 5.5 agents saw only the instruction and the development data;
their programs were graded on the hidden sets by the real verifier. A **low-effort** run assumed
free one-hour activity blocks, did no validation against known truth, and **failed 6 of 25**
checks (hidden sets 3, 4 and 6). A careful run (default effort, 3 h 45 min) tested block,
switching and persistent models on its own simulations, found no clock-aligned structure in the
data, modelled the level as a latent AR(1) with MCMC, and **passed 25 of 25**. Both trials used
the statement before the two identifiability restrictions (kernel ranges, level correlation
bound) were added on 2026-10-17; they were not repeated with the current statement.

**Runs.** With the current verifier (2026-10-17, including the no-network filter): the exit-path isolation check passed on every path; in the verifier image run *with* internet access, the network block refused the probe estimator's IPv4/IPv6 sockets and its HTTPS request while AF_UNIX and numba parallel worked, and `test_graded_offline` passed; the network-dependent control and nop scored 0, and the reference scored 1 (26 of 26 checks). Earlier the same day, before the filter was added (the filter only refuses sockets, which no other control uses): all other controls above as expected, Harbor oracle reward 1 and Harbor nop reward 0 (each wrote only `reward.txt`). With the earlier verifier (2026-10-10), Harbor oracle ×5 scored reward 1 in 5 of 5 trials and Harbor nop scored 0 (neither left a `reward.json`). At the grading limits (2 CPUs, 4 GB, no network) the reference takes 94 s on the largest hidden set (32,408 events) and 52–69 s on the others measured, against the 600 s per-run limit. The **offline oracle check passed**: the agent image builds, contains no solution, ground truth or hidden data, and `solve.sh` runs to completion with `--network none`.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see `solution/`): the calibration rows (`calibration_runs.jsonl`) and table, every control's verifier result (`control_results.json`), the run records (`runs.txt`), the blind trials (`blind_trials.txt`), the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`) and the identifiability analysis (`identifiability.py`, `identifiability*.json`).
