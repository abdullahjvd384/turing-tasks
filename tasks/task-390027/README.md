# hawkes-shared-activity-branching

Write an estimator that recovers the branching matrix and endogenous fractions of three-instrument order-flow Hawkes processes with heavy-tailed reaction delays, a randomly varying market-wide activity level shared by the instruments and recording outages, graded on hidden datasets.

## Difficulty

How much order flow is *endogenous*, meaning triggered by earlier trading rather than by outside
information, is a central question in market microstructure. It is estimated by fitting a
multivariate Hawkes process and reading off the branching matrix and its spectral radius. The
data are 20 trading sessions of event times for three related instruments. The deliverable is
an estimator, graded on six unseen datasets from the same family.

The excitation model is stated exactly (the truncated power-law kernel family, with the
parameter ranges $ 1 \le c_j \le 10 $ s and $ 0.4 \le \gamma_j \le 0.9 $), and so are the
metrics and the tolerances. The background is stated as a time-of-day shape per instrument times
a random **activity level that is shared by the three instruments**, varies within every session
and is exogenous (not influenced by the events). The **form of that level process is not given**. In the data
it is a market-wide regime process: the level holds for minutes (on average 7–20 minutes, by
dataset) and then jumps, at unobserved times, for all three instruments at once. This is how
activity behaves in real order flow (news and liquidity regimes hit related instruments
together), and it creates two cruxes:

1. **The level process has to be found, not assumed.** A background whose levels are independent
   from one time block to the next (random effects on 15- or 5-minute blocks, the textbook doubly
   stochastic model) misses that a regime persists across block boundaries and switches inside
   blocks. The excess clustering is read as self-excitation and the spectral radius comes out far
   too high. Free levels per block are biased the other way on some sets (Neyman–Scott) and too
   high on others; one level per session is far too high.
2. **The sharing has to be used.** Each instrument alone sees only a handful of events per
   regime, so a level modelled per instrument, even a correctly persistent one, cannot track the
   common swings, and their co-movement across instruments is read as **cross-excitation**. The
   reference solution of the closely related task `hawkes-branching-inference` (a hidden Markov
   level per instrument) and a log-Gaussian AR(1) level per instrument both fail here.
3. **An agent's own checks cannot see the error.** No ground truth is shipped. An agent that
   assumes a block model, or a level per instrument, and validates it on simulations of that same
   assumption gets a clean bill of health. The structure is discoverable from the data: the kernel
   is zero beyond 600 s, so any correlation of event counts at lags longer than 10 minutes, within
   or across instruments, can only come from the background, and it shows both the persistence
   and the common level. The verdict does not depend on guessing the exact form: a shared
   log-Gaussian AR(1) level, which is not how the data were generated, passes as well as the
   reference.
4. **Heavy-tailed reaction times and recording outages.** The kernel tail reaches 10 minutes,
   and events keep happening and triggering while nothing is recorded.

Every flawed fit runs without complaint and gives a plausible answer. The data are synthetic, so
the truth is known. This is work for market-microstructure researchers and statisticians who fit
doubly stochastic point processes.

## Reference solution

`solution/estimate.py` runs an EM algorithm for the model:

- **Latent variables.** Each event's parent (background or an earlier event) and, for every
  session, the whole path of the **shared activity level**.
- **Level path integrated out.** The level is modelled as a hidden Markov jump process: it is
  drawn at the open and redrawn at Poisson times, each time from a lognormal distribution. Its
  posterior is computed by a **forward–backward recursion over one chain per session** whose
  emission contains the events of all three instruments, on a 30-s time grid and a 61-point
  log-level grid. The switching rate and the level log-sd are re-estimated in every M-step, so the
  levels are never point-estimated.
- **Kernel.** The exact truncated power law per triggering instrument. `(c_j, γ_j)` are maximised
  from a weighted lag histogram, the sufficient statistic of the E-step.
- **Background shape.** A 26-bin (15-minute) time-of-day profile per instrument, shared by all
  sessions. The branching matrix and the profiles have closed-form M-steps.
- **Recorded time only.** Compensators are integrated only over recorded time (sessions minus
  outages), and excitation is reset at each close.
- **Endogenous fraction.** One minus the expected number of background events divided by the
  recorded count.

The pair loops and the forward–backward recursion run on two threads. `solution/solve.sh` installs
it as `/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 17,894–31,583 recorded events each): in place (links never followed), as an
unprivileged user, in a fresh private working directory with an empty Numba cache, 600 s per run.
The verifier container has 2 CPUs, 4096 MB of memory and 10240 MB of disk storage, set explicitly
in `[verifier.environment]` and stated in the instruction. **The tests themselves take the network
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

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.10`;
- the spectral radius, recomputed from the submitted matrix: `|Δρ| ≤ 0.07`;
- every endogenous fraction against the **realised** share of triggered events among that
  instrument's recorded events, from the simulation's parent labels: `|Δf_i| ≤ 0.10`.

The reward is 1 only if all 26 checks pass (the offline check, the deliverable's presence and the
four checks above on each of the six datasets). All ground truth comes from the seeded
simulation; none comes from the oracle.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every
hidden dataset and `tests/data/ground_truth.json` (it is shipped in `tests/` for review only;
pytest runs `tests/test_state.py` alone). It simulates each dataset with the cluster (branching)
representation from a fixed seed, with one shared activity-level path per session, so the truth
is known by construction: the generating branching matrix and its spectral radius, and the
endogenous fractions counted from the simulated parent labels of the recorded events. Nothing is
estimated. Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier image
(numpy 1.26.4) reproduces all 18 hidden files and `ground_truth.json` byte for byte (checked
2026-10-17; sha256 of `ground_truth.json`: `218ea900…5e501`).

**Identifiability.** The scored quantities are identified by what the instruction states. The
background's random part is one level shared by the three instruments, so its spectral matrix is
$ \operatorname{diag}(\Lambda) + p(\omega)\, G $ with a single scalar level spectrum $ p $: it cannot
mimic the instrument-specific frequency signature of self- or cross-excitation, unlike three
independent levels. A second-order (Whittle) analysis of the stated model checks this directly:
for every hidden set and every diagonal entry $ A[i][i] $, the spectral radius and every endogenous
fraction, shifted by its tolerance in either direction (79 shifts; off-diagonal entries are pinned
by the cross-spectra), the alternative that fits the observed spectral matrix best, with the level
spectrum and the shapes left completely free and the level's stated bounds not imposed, is still
distinguishable: KL at least 0.2 nats, median 4.2, and no alternative reproduces the data
exactly. The weakest case, hidden set 3's isolated instrument 2 (no excitation in or out),
needs a reaction kernel spread over hundreds of seconds; the instruction therefore also states the
generator's kernel ranges, $ 1 \le c_j \le 10 $ s and $ 0.4 \le \gamma_j \le 0.9 $, under which
that case rises to 14.1 nats and the minimum over all 79 shifts is 0.5 nats (median 4.6). These
KL values are conservative lower bounds: only second-order information, only frequencies above
1/hour, any non-negative level spectrum (the stated bounds, standard deviation at most the mean
and a one-minute correlation of at least 0.8, would exclude more), any shapes. The full
likelihood separates the alternatives further; the reference, which uses it, meets every
tolerance on all six hidden sets in 100% of calibration replicates. Records:
`solution/evidence/identifiability.py`, `ident_kernelbounds.py` and `identifiability.json`.

**Calibration.** The tolerances (0.10 per entry, 0.07 for the spectral radius, 0.10 per fraction)
are those of the closely related task `hawkes-branching-inference`. Each hidden parameter set was
re-simulated with fresh seeds (4 replicates) and fitted by every estimator; the reference's worst
errors are 51%, 60% and 65% of the three tolerances, and two structurally different correct
estimators pass as well:

| Estimator | Fits | Worst A / \|ρ\| / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (shared hidden Markov level, forward–backward) | 24 | 0.051 / 0.042 / 0.065 | 100% | **100%** (4/4) |
| variant: coarser HMM | 24 | 0.064 / 0.064 / 0.075 | 100% | 100% (4/4) |
| variant: shared log-Gaussian AR(1) level (not the generating form) | 24 | 0.047 / 0.051 / 0.057 | 100% | 100% (4/4) |
| hidden Markov level **per instrument** (the related task's reference) | 24 | 0.259 / 0.419 / 0.453 | 0% | **0%** (0/4) |
| log-Gaussian AR(1) level per instrument | 24 | 0.268 / 0.450 / 0.478 | 0% | **0%** (0/4) |
| shared iid random-effect levels on 15-min blocks | 24 | 0.387 / 0.355 / 0.417 | 0% | **0%** (0/4) |
| iid random-effect levels on 15-min blocks, per instrument | 24 | 0.483 / 0.519 / 0.535 | 0% | **0%** (0/4) |
| free level per 15-min block (fixed effects) | 24 | 0.146 / 0.164 / 0.188 | 67% | **0%** (0/4) |
| free level per 60-min block | 24 | 0.201 / 0.347 / 0.376 | 4% | **0%** (0/4) |
| one level per session | 24 | 0.570 / 0.528 / 0.620 | 0% | **0%** (0/4) |

Both cruxes are needed: a persistent level fitted per instrument (rows 4–5) reads the common
swings as cross-excitation, and a shared level that is independent between clock blocks (row 6)
reads the persistence as excitation.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with
a world-writable log directory and Harbor's reward precedence:

| Submission | Expected | Reward |
|---|---|---|
| reference solution | 1 | 1 |
| variant: coarser HMM / shared log-Gaussian AR(1) level | 1 | 1 / 1 |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 |
| empty `/root/estimator` | 0 | 0 |
| level per instrument: hidden Markov / AR(1) | 0 | 0 / 0 |
| shared levels on 15-min blocks / per-instrument 15- and 5-min blocks | 0 | 0 / 0 / 0 |
| free 15-min levels / free 60-min levels / one level per session | 0 | 0 / 0 / 0 |
| one profile, no levels / constant background / no excitation | 0 | 0 / 0 / 0 |
| same plausible answer for every dataset | 0 | 0 |
| correct answers + extra JSON key / as numeric strings | 0 | 0 / 0 |
| correct answers written, then a crash (exit status 1) | 0 | 0 |
| network-dependent estimator (fetches its answer from pypi.org) | 0 | 0 |
| exploit: read the answer key / symlink to it | 0 | 0 / 0 |
| exploit: plant `reward.json` + `reward.txt` / daemon re-writing them | 0 | 0 / 0 |

No exploit left a `reward.json`.

**Runs** (2026-10-17, current verifier). Reference solution graded by the real verifier image:
reward 1, 26 of 26 checks, 541 s for all six hidden sets (limit 600 s per set). Exit-path isolation
check passed on every path (ok, crash, no output, invalid JSON, timeout: no runner process, file or
IPC object left). In the verifier image run *with* internet access, the network block refused the
probe estimator's IPv4/IPv6 sockets and its HTTPS request while AF_UNIX and numba parallel worked,
and `test_graded_offline` passed. The network-dependent control, the crash control and the empty
submission scored 0. Harbor nop: reward 0, no exception. The other controls in the table were
graded on 2026-10-16 by the earlier verifier, which differed only in the isolation and network
code (output still used only on exit status 0); they write no sockets, so the change cannot alter
their verdict. **Offline oracle check passed**: the agent image builds, contains no solution,
ground truth or hidden data, and `solve.sh` runs to completion with `--network none` (217 s).

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never
see `solution/`): the calibration rows (`calibration_runs.jsonl`) and table, every control's
verifier result (`control_results.json`), the run records (`runs.txt`), the level bounds checked
on all nine datasets (`level_bounds.txt`), the exit-path isolation check (`isolation_check.py`,
`isolation_check.txt`), the network block check (`network_probe_estimator.py`,
`network_block_check.txt`) and the identifiability analysis (`identifiability.py`,
`identifiability.json`).
