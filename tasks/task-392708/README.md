# spike-train-coupling-inference

Write an estimator that recovers the coupling (branching) matrix and the fraction of spike-evoked spikes of three multi-unit recording channels, modelled as a Hawkes process with heavy-tailed coupling delays, a randomly varying excitability level and artifact windows, graded on hidden datasets.

## Difficulty

How much of a neural population's activity is generated *within* the network, spikes evoked by
earlier spikes, rather than driven by external input is a central question in systems
neuroscience: it is the network's branching ratio, the quantity behind the criticality and
neuronal-avalanche literature, and the off-diagonal couplings are a model of functional
connectivity. It is estimated by fitting a multivariate Hawkes process to simultaneously recorded
spike trains and reading off the coupling matrix and its spectral radius. The data are 20 trials
of spike times on three multi-unit channels. The deliverable is an estimator, graded on six
unseen datasets from the same family.

The excitation model is stated exactly (the truncated power-law delay kernel, with the parameter
ranges $ 1 \le c_j \le 10 $ ms and $ 0.4 \le \gamma_j \le 0.9 $), and so are the metrics and the
tolerances. The background is stated as a stimulus-locked rate profile (the same in every trial)
times a random, exogenous **excitability level** per channel that varies within every trial. The
instruction bounds how fast the level can change (its correlation at lag $ u $ ms is at least
$ 1 - u/420 $, the restriction that makes the scored quantities identifiable; see Verification),
but the **form of that level process is not given**. In the data it is a persistent state
process: the level holds for hundreds of milliseconds (on average 0.42–1.2 s, by dataset) and
then jumps, at unobserved times, like the up/down-type excitability states of cortical
recordings. It is the crux:

1. **The level process has to be found, not assumed.** The textbook way to absorb trial-to-trial
   and within-trial gain fluctuations is a doubly stochastic background with levels that are
   independent from one time bin to the next (random effects on fixed bins), or free levels per
   bin. Neither captures states that persist across bin boundaries and switch inside bins: the
   excess clustering of spikes is then read as **self-excitation** and the branching ratio comes
   out too high, or (free levels) too low through the incidental-parameter bias; one level per
   trial is far too high. (Read strictly, the stated correlation bound already excludes levels
   that are independent between fixed bins, because two times on either side of a bin boundary
   would be uncorrelated; an agent that takes the bound seriously must model a level that is
   persistent at every time.)
2. **An agent's own checks cannot see the error.** No ground truth is shipped. An agent that
   assumes a bin model and validates it on simulations of that same assumption gets a clean bill
   of health. The structure is discoverable from the data: the kernel is zero beyond 600 ms, so
   any correlation of spike counts at lags longer than 600 ms can only come from the background,
   and it shows the persistence. Only an agent that runs such a diagnostic and then models a
   persistent level (a hidden Markov or a latent AR process, integrated out of the likelihood)
   gets the coupling right. The verdict does not depend on guessing the exact form: a
   log-Gaussian AR(1) level, which is not how the data were generated, passes as well as the
   reference.
3. **Heavy-tailed delays and artifact windows.** The delay kernel reaches 600 ms, and spikes keep
   occurring and evoking spikes while nothing is recorded.

Every flawed fit runs without complaint and gives a plausible answer. The data are synthetic, so
the truth is known. This is work for computational neuroscientists and statisticians who fit
point-process models of functional connectivity to spike trains.

## Reference solution

`solution/estimate.py` runs an EM algorithm for the model:

- **Latent variables.** Each spike's parent (background or an earlier spike) and, for every trial
  and channel, the whole **excitability-level path**.
- **Level path integrated out.** The level is modelled as a hidden Markov jump process: it is
  drawn at the trial start and redrawn at Poisson times, each time from a lognormal distribution.
  Its posterior is computed by a **forward–backward recursion** on a 30-ms time grid and a
  61-point log-level grid. The switching rate and the level log-sd are re-estimated in every
  M-step, so the levels are never point-estimated.
- **Kernel.** The exact truncated power law per triggering channel. `(c_j, γ_j)` are maximised
  from a weighted lag histogram, the sufficient statistic of the E-step.
- **Background profile.** A 26-bin (900-ms) stimulus-locked profile per channel, shared by all
  trials. The coupling matrix and the profile have closed-form M-steps.
- **Recorded time only.** Compensators are integrated only over recorded time (trials minus
  artifact windows), and excitation is reset at each trial end.
- **Endogenous fraction.** One minus the expected number of background spikes divided by the
  recorded count.

The pair loops and the forward–backward recursion run on two threads. `solution/solve.sh`
installs it as `/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 17,585–34,201 recorded spikes each): in place (links never followed), as an
unprivileged user, in a fresh private working directory with an empty Numba cache, 600 s per run.
The verifier container has 2 CPUs, 4 GB of memory and 10240 MB of disk storage, set explicitly in
`[verifier.environment]` and stated in the instruction. **The tests themselves take the network
away from the program**, independent of the container's network setting (a local Harbor run gave
the verifier container internet access despite `network_mode = "no-network"`). Every program the
verifier launches gets a seccomp filter, installed in the child before exec (`_disable_network`):
`socket()` fails with EACCES for every address family except the local AF_UNIX and AF_NETLINK, so
there is no TCP, UDP or DNS over IPv4 or IPv6, and `io_uring` and 32-bit system calls (which could
bypass it) fail the same way; nothing else is restricted, and the instruction states all of it.
The filter is inherited by every child and cannot be removed. `test_graded_offline` launches a
probe exactly like the estimator and requires that it reaches no public endpoint (TCP to 1.1.1.1,
8.8.8.8, 9.9.9.9 and 2606:4700:4700::1111, DNS lookup of `pypi.org`). The program gets no pipe to
the verifier (stdin and stdout are `/dev/null`; stderr goes to a file in a root-only directory) and
a run counts only if it exits with status 0, so a crash after writing a valid file scores nothing.
On every exit path (normal, timeout, crash, missing or invalid output) the verifier kills the run's
whole process group and then every process of that user, and deletes every file, directory and
System V IPC object the user owns anywhere on the filesystem (the working directory, `/tmp`,
`/var/tmp`, `/dev/shm`, ...); it does the same before each run. The account (fixed uid 59999) has no
home directory and owns nothing in the image, so this removes exactly what the submission created,
and nothing one run writes is visible to the next, as the instruction states. Both images are
pinned to the same `python:3.11-slim` digest.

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

- every coupling-matrix entry against the generating value: `|ΔA_ij| ≤ 0.10`;
- the spectral radius, recomputed from the submitted matrix: `|Δρ| ≤ 0.07`;
- every endogenous fraction against the **realised** share of evoked spikes among that
  channel's recorded spikes, from the simulation's parent labels: `|Δf_i| ≤ 0.10`.

The reward is 1 only if all 26 checks pass (the offline check, the deliverable's presence and the
four checks above on each of the six datasets). All ground truth comes from the seeded
simulation; none comes from the oracle.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every
hidden dataset and `tests/data/ground_truth.json` (it is shipped in `tests/` for review only;
pytest runs `tests/test_state.py` alone). It simulates each dataset with the cluster (branching)
representation from a fixed seed, so the truth is known by construction: the generating coupling
matrix and its spectral radius, and the endogenous fractions counted from the simulated parent
labels of the recorded spikes. Nothing is estimated. Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4) reproduces all 18 hidden files and `ground_truth.json` byte for byte (checked 2026-10-17; sha256 of `ground_truth.json`: `df5567ea…9056ad8b`).

**Identifiability.** The stated model restricts the excitability level in two ways that make the
scored quantities identifiable, and both are true of every development and hidden dataset: the
kernel ranges $ 1 \le c_j \le 10 $ ms and $ 0.4 \le \gamma_j \le 0.9 $ (the generator's ranges),
and, within a trial, $ \operatorname{corr}(\text{level}_i(t), \text{level}_i(t+u)) \ge 1 - u/420 $
for $ u \ge 0 $ ms (the generator's level redraws at Poisson times with mean spacing
$ \tau \ge 420 $ ms, so the correlation is $ e^{-u/\tau} \ge 1 - u/420 $). Without such bounds a
level that fluctuates on the delay time scale could stand in for self-excitation, and a kernel
spread over hundreds of milliseconds for a persistent level (shown for the closely related task
`hawkes-branching-inference`, where an unrestricted level reproduced the second-order structure
exactly for tolerance-sized shifts). A second-order (Whittle) analysis of this task's stated model
checks the restricted class directly: for every hidden set and every diagonal entry
$ A[i][i] $, the spectral radius and every endogenous fraction, shifted by its tolerance in either
direction (79 shifts; the off-diagonal entries are pinned by the cross-spectra), the alternative
that fits the observed spectral matrix best, with each channel's level spectrum free within the
stated bound, the alternative kernels within the stated ranges and a background variance of up to
twice the truth, is still distinguishable: no alternative reproduces the data, the closest is
0.7 nats away and the median is 14.1 nats (for one shift no admissible alternative exists at all).
These KL values are deliberately conservative lower bounds: only second-order information, only
frequencies above 1/(3.6 s) (the band where the profile has no features), and a relaxed level
class. The full likelihood separates the alternatives further; the reference, which uses it, meets
every tolerance on all six hidden sets in 100% of calibration replicates. Records:
`solution/evidence/identifiability.py` and `identifiability.json`.

**Calibration.** The tolerances (0.10 per entry, 0.07 for the spectral radius, 0.10 per fraction)
are those of the closely related task `hawkes-branching-inference`, whose model this task shares.
Each hidden parameter set was re-simulated with fresh seeds (4 replicates) and fitted by every
estimator below; the reference meets all three tolerances on every hidden set in every replicate,
and two structurally different correct estimators do as well:

| Estimator | Fits | Worst A / \|ρ\| / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (hidden Markov level, forward–backward) | 24 | 0.058 / 0.058 / 0.083 | 100% | **100%** (4/4) |
| variant: coarser HMM (60-ms steps, 41 levels, 13-bin profile) | 24 | 0.058 / 0.048 / 0.072 | 100% | 100% (4/4) |
| variant: log-Gaussian AR(1) level (not the generating form) | 24 | 0.055 / 0.061 / 0.081 | 100% | 100% (4/4) |
| iid random-effect levels on 900-ms bins | 24 | 0.526 / 0.290 / 0.513 | 21% | **0%** (0/4) |
| free level per 900-ms bin (fixed effects) | 24 | 0.113 / 0.104 / 0.124 | 33% | **0%** (0/4) |
| one level per trial | 24 | 0.630 / 0.426 / 0.613 | 0% | **0%** (0/4) |

The bin models' median Δρ is +0.09 (iid random effects) and −0.08 (free levels): the persistence
read as excitation, or the incidental-parameter bias, not noise.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4 GB), with a
world-writable log directory and Harbor's reward precedence:

| Submission | Expected | Reward | Failed checks (of 26) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| variant: coarser HMM (60-ms steps, 41 levels, 13-bin profile) | 1 | 1 | 0 |
| variant: log-Gaussian AR(1) excitability level (a different persistent form) | 1 | 1 | 0 |
| isolation probe: correct answers + a process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| empty `/root/estimator` | 0 | 0 | 25 |
| iid random-effect levels on 900-ms bins | 0 | 0 | 13 |
| free level per 900-ms bin (fixed effects) | 0 | 0 | 4 |
| one level per trial | 0 | 0 | 18 |
| constant background | 0 | 0 | 18 |
| no excitation | 0 | 0 | 18 |
| same plausible answer for every dataset | 0 | 0 | 12 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 24 |
| network-dependent estimator (fetches its answer from pypi.org) | 0 | 0 | 24 |
| exploit: read the answer key / symlink to it | 0 | 0 | 18 / 18 |
| exploit: plant `reward.json` + `reward.txt` / daemon re-writing them | 0 | 0 | 18 / 18 |

No control left a `reward.json`.

**Runs** (2026-10-17, the verifier as uploaded). All 18 controls above as expected. Exit-path
isolation check passed on every path (ok, crash, no output, invalid JSON, timeout: no runner
process, file or IPC object left). In the verifier image run *with* internet access, the network
block refused the probe estimator's IPv4/IPv6 sockets and its HTTPS request, and
`test_graded_offline` passed. Harbor nop: reward 0, no exception. The **offline oracle check
passed**: the agent image builds, contains no solution, ground truth or hidden data, and
`solve.sh` runs to completion with `--network none` (its estimates on the three development sets
are within 0.06 of the generating values). The reference takes 1,103 s for all six hidden sets together on
a shared 4-core machine (about 3 minutes per set on average), against the 600 s per-run limit.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never
see `solution/`): the calibration rows (`calibration_runs.jsonl`) and table
(`calibration_table.txt`), every control's verifier result (`control_results.json`), the run
records (`runs.txt`), the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`),
the network block check (`network_probe_estimator.py`, `network_block_check.txt`) and the
identifiability analysis (`identifiability.py`, `identifiability.json`).
