# line-stop-cascades

Write an estimator that recovers the cascade size and the counterfactual load reduction of every station of a three-station production line from logged micro-stops, modelled as a Hawkes process with truncated power-law follow-on delays, a randomly varying line-condition level shared by the stations and data-logger outages, graded on hidden datasets.

## Difficulty

On a high-speed beverage can line, a stop fault at one station starves the stations downstream, blocks the ones
upstream and often repeats after the restart, so stop faults cause further stop faults. Reliability and maintenance engineering need two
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
level that is **shared by the three stations** and exogenous (not influenced by the stops). The instruction
states the level's structure: within a shift it is piecewise constant, jumping at the times of a Poisson
process to independent draws from a lognormal law with mean 1 and log-sd 1.1, and it gives the shift profile's
family with ranges for its two coefficients. It leaves the **jump rate open**, bounded only by a one-minute
correlation of at least 0.8 (a mean time between jumps of at least 269 s). In the data the level holds for a few minutes (on average 4.7–8.5 minutes, by dataset), then
**jumps by large factors** (log-sd 1.1), at
unobserved times, on all stations at once. The mechanism is the condition of the cans being run: every station handles the same cans within seconds of each other, and the
condition (dents, flange damage, how the cans were stored and handled) sets how often they jam. It changes from pallet to pallet, a full pallet
lasting about that long at the line's speed, and within a pallet by layer or damaged stack. Follow-on stops come seconds to several minutes after their cause, so the two time scales
overlap. This creates the cruxes:

1. **The shared jump level has to be integrated out of the likelihood.** Knowing that the level jumps does
   not rescue the generic ways of absorbing a varying background:
   - a **nonparametric smoother** of the pooled stop rate (kernel-smoothed counts, iterated with
     the excitation fit) has no good window: a narrow one swallows the slower follow-on stops into
     the level, a wide one blurs the large jumps into fake causation;
   - **block** levels misread regimes that cross block boundaries, and one level per shift is far too
     high;
   - a **per-station** level cannot track the common swings and reads their co-movement as
     cross-station causation.

   A smooth shared level (log-Gaussian AR(1)) is outside the stated class, because the instruction says
   the level jumps. It is a near miss: in calibration it passes 83 % of the datasets but all six in only one
   of three replicates, and it fails the shipped files (Controls). The models that work integrate a shared
   jump level out of the likelihood, with any law for the values: a hidden Markov chain over a lognormal
   level in the reference, a finite-state Markov-modulated level with free values in the comparator.
2. **The counterfactuals amplify every such error.** The scored quantities pass through
   $ (I - A)^{-1} $: a branching matrix that is somewhat too large gives cascade sizes and load
   reductions that are much too large, so a model has to be right, not merely close, about where
   the clustering comes from.
3. **An agent's own checks cannot see the error.** No ground truth is shipped, and an agent that
   validates a smoother, a block model or a per-station level on simulations of that same
   assumption gets a clean bill of health. The instruction says that the level jumps, not how often or by
   how much; stop counts show the abrupt, common shifts across all stations (Synthetic data, below). Lags beyond
   the 600-s kernel do not separate level from causation: one generation of follow-on stops ends at
   600 s, but chains of several generations reach further (the covariance density of a Hawkes process
   contains every convolution power of the kernel; Hawkes 1971). Only the joint likelihood separates them.

Every flawed fit runs without complaint and gives plausible numbers. The data are synthetic, so
the truth is known. This is work for reliability engineers and applied probabilists who model
cascading failures with self-exciting point processes.

**Expert time: about 18 hours**, best case, for a reliability statistician who already fits Hawkes
processes by EM: 2 h to explore the data and establish the common abrupt swings and the outages; 6 h to
write the likelihood with the shared level and implement its forward–backward recursion, with the parent
labels and the exact truncated kernel on recorded time; 1 h for the counterfactual quantities and the
rates they need; 2 h to bring one fit under 600 s on 2 CPUs; 3 h to try and reject the simpler
backgrounds; 4 h to validate on simulations with regimes, cross-station causation and outages. The
agent budget (5 h) exceeds one tenth of this.

**Physical premise.** The story is a high-speed beverage can line fed from pallets of empty cans. Three container-handling stations are
coupled by short conveyors holding seconds of cans and by line-control interlocks. The log holds the stop faults raised by the station
controllers, not stoppage episodes: one stoppage can raise several faults. Station labels do not follow the line's order. Every generated
effect against the real mechanism (`premise_facts.txt`):

| Quantity | Generated (hidden data) | Real-world range | Source |
|---|---|---|---|
| Delay from a stop fault to the fault it causes | median 12–28 s, 90 % within 158–190 s, 15–20 % beyond 100 s, cut at 600 s; the density is highest at zero delay (7–17 % under 2 s, 33–48 % beyond 30 s) | different causes act at different delays. Interlocks and repeat faults during one stoppage come within seconds, with no minimum delay because a controller logs them as they occur; a conveyor holding seconds of cans runs empty or full in tens of seconds; restart, speed ramps and buffer recovery reach minutes. We found no published delay distribution, and one delay law per causing station, whatever the receiver, is a simplification that the instruction states | Gershwin (1994); Li and Meerkov (2009), for blocking and starving; the delay law is a stated assumption |
| Faults directly caused by one fault, $ A_{ij} $ | diagonal 0–0.48, off-diagonal up to 0.40; spectral radius 0.23–0.55 (subcritical). hidden_3 has one uncoupled station; hidden_6 has a one-way ring with no reverse links | self-excitation comes from re-jams and repeat faults after a restart; cross-station effects from blocking, starving and interlocks. A backup signal can stop a station without passing through the one between, which is how a ring arises; a station on a bypass lane stays uncoupled. A value above 1 would be a runaway. We found no published branching ratio | Kuo, Lim and Meerkov (1996), for measured blockage and starvation; the size and the interlock pattern are stated assumptions |
| Stop rate | 398–861 recorded per 6.5-h shift for the line, 133–287 per station (61–133 per hour for the line) | vendor pages on packaging lines report 40 to 187 micro-stops per shift, counting stoppages rather than faults; we found no peer-reviewed count, though short stops are a main loss on real bottling lines (57 % of one line's inefficiency). The generated rates per station are around the top of that range, and per line 2 to 5 times its top. A common rescaling of the rates leaves the scored quantities unchanged, because cascade sizes depend only on $ A $ and load reductions only on the ratios of $ m $: the rate sets how much information a dataset holds, not the answer | vendor pages (below); Zennaro et al. (2018); a stated assumption, needed so that one dataset determines the scored quantities |
| Stop duration | not recorded: the log holds fault times, not durations | vendor pages give 2–30 s per micro-stop. Several logged faults can belong to one stoppage, so faults per hour times duration overstates the lost time | an idealisation that the instruction states |
| Dependence between stops | self-excitation across stations | failures are often modelled as independent for tractability, and that assumption has been assessed on automotive lines; this reference does not give a size for self-excitation | Inman (1999), for the assumption |
| Line-condition level: time scale | regimes of 4.7–8.5 min on average, 7–13 changes per hour, on all stations at once; exponential lengths (Poisson jump times, as the instruction states), so 38–58 % of regimes are under 4.1 min and 11–19 % under 1 min | a regime is a stretch of cans in one condition. Its mean scale is the pallet: a full pallet holds 8,169 12-oz cans (other makes 6,613–8,096), and filler-seamer lines are listed at 600 to 2,000 cans per minute, so one pallet lasts 4.1 min at 2,000 per minute and 13.6 min at 600, and the generated means correspond to 961–1,750 cans per minute. Pallets alone would be far more regular: the shorter regimes stand for changes inside a pallet, whose 21 layers of 389 cans last 13–24 s each at those speeds (a damaged layer or stack, a mixed lot). The stations share one level because cans cross them within seconds, short against these regimes | pallet: GW Kent listing; speeds: CFT, MHI (below); the exponential law is a stated assumption |
| Line-condition level: spread | standard deviation 1.534 times the mean (lognormal, log-sd 1.1); one standard deviation of the change between consecutive regimes is a factor 4.7 | dented and damaged can flanges are a known defect from handling and machine contact, and materials are reported as the usual cause of jams on cartoning machines. We found no published ratio of stop rates between stretches of cans, so this size is an assumption, and it is material to the task: the level is what confounds the matrix | US patent 2,534,220 and US patent 4,552,189, for flange damage; Packaging World (below), for cartons, not cans |
| Line-condition level: idealisations | consecutive regimes independent, level not influenced by the stops | stretches of cans from one lot are more alike than this, and a bad stretch takes longer to run because the line stops more often, so real regime length would rise with the level. The instruction states the level as exogenous, and the generator does not model either effect | stated assumptions of the generator |
| Logger outages | 20–55 min per shift (5–14 % of the time) | no published figure; the high end describes an unreliable logger without buffering or backfill | a stated assumption |
| Shift profile | the stated quadratic family; largest/smallest within the first or last hour at most 1.89; between a shift's edge and its middle a factor of 4.9 to 9.5 | start-up losses are a standard loss category; we found no source for a rise at the end of a run, or for the size | Nakajima (1988), for start-up; the rest is a stated assumption |
| Daily schedule | one 6.5-h run per day, at the same hours, on 20 consecutive days | a single daily run of one product is a simplification; real lines add changeovers | a stated assumption |

The rates, the level's spread and the outage share are modelling assumptions rather than measured values.

**Scientific background.** Hawkes processes and their cluster representation: Hawkes (1971); Hawkes and
Oakes (1974); Bacry, Mastromatteo and Muzy (2015). EM over latent parent labels: Veen and Schoenberg (2008).
Doubly stochastic processes and Markov-modulated levels: Cox (1955); Fischer and Meier-Hellstern (1993);
forward–backward recursion: Rabiner (1989).
- Bacry, E., Mastromatteo, I., Muzy, J.-F. (2015). Hawkes processes in finance. *Market Microstructure and Liquidity* 1(1), 1550005.
- Cox, D. R. (1955). Some statistical methods connected with series of events. *Journal of the Royal Statistical Society B* 17(2), 129–164.
- Fischer, W., Meier-Hellstern, K. (1993). The Markov-modulated Poisson process (MMPP) cookbook. *Performance Evaluation* 18(2), 149–171.
- Gershwin, S. B. (1994). *Manufacturing Systems Engineering*. Prentice Hall.
- Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika* 58(1), 83–90.
- Hawkes, A. G., Oakes, D. (1974). A cluster process representation of a self-exciting process. *Journal of Applied Probability* 11(3), 493–503.
- Inman, R. R. (1999). Empirical evaluation of exponential and independence assumptions in queueing models of manufacturing systems. *Production and Operations Management* 8(4), 409–432.
- Kuo, C.-T., Lim, J.-T., Meerkov, S. M. (1996). Bottlenecks in serial production lines: a system-theoretic approach. *Mathematical Problems in Engineering* 2.
- Li, J., Meerkov, S. M. (2009). *Production Systems Engineering*. Springer.
- Nakajima, S. (1988). *Introduction to TPM: Total Productive Maintenance*. Productivity Press.
- Zennaro, I., Battini, D., Sgarbossa, F., Persona, A., De Marchi, R. (2018). Micro downtime: data collection, analysis and impact on OEE in bottling lines, the San Benedetto case study. *International Journal of Quality & Reliability Management* 35(4), 965–995.
- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE* 77(2), 257–286.
- Veen, A., Schoenberg, F. P. (2008). Estimation of space–time branching process models in seismology using an EM-type algorithm. *Journal of the American Statistical Association* 103(482), 614–624.
- Vendor pages on micro-stops, not peer-reviewed: Oxmaint, *Minor Stoppages: Hidden OEE Loss in FMCG Lines*; TeepTrak, *Micro-stops on packaging lines*; Fabrico, *Micro stops in manufacturing*.
- Can defects: US patent 2,534,220, *Machine for straightening can body flanges*; US patent 4,552,189, *Machine and method for cleaning can flanges*.
- Supplier and trade pages, not peer-reviewed: GW Kent, *12 oz. Aluminum Cans, Standard, Full Pallet (8,169 cans)*, https://www.gwkent.com/12-oz-can-standard-ardagh-bpani-full-pallet-21-rows.html; TricorBraun, 12-oz can listing (6,613 per pallet); Mitsubishi Heavy Industries, *Filling Machine* (2,000 350-ml cans per minute), https://www.mhi.com/business/products-services/industrial-machinery/food-packaging-machinery/filling-machine; CFT Group, integrated filler-seamer (600 cans per minute); Packaging World, *Four Steps to Avoiding Common Pitfalls Related to Cartoning Equipment*, https://www.packworld.com/home/article/22223594/four-steps-to-avoiding-common-pitfalls-related-to-cartoning-equipment.

## Reference solution

`solution/estimate.py` runs an EM algorithm for the model and then evaluates the stated formulas. Its
code keeps the words instrument and session for station and shift.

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
- **Approximations.** The reference is not the exact likelihood of the generator, in these ways:
  - The level is constant within a 30-s step on a fixed log grid from −3 to 3: a jump falls inside 6–10 % of the
    steps, and about 1.5 % of the lognormal regime values lie below the grid (the grid's end stands in for them).
  - Stops inside outages are not imputed: their follow-on stops count as fresh in the fit, and the likelihood runs on recorded time only.
  - The profile is piecewise constant (15-min bins); the kernel is fitted from 300 logarithmic lag bins, with
    search bounds wider than the stated class (0.05 to 300 s, 0.05 to 5); EM stops at a log-likelihood change below 0.05 or after 300 iterations.

  Measured effect: the coarser variant (`hmm_coarse`: 60-s steps, 41 levels, 13-bin profile, another starting point) moves the scored quantities by at most 0.156 / 0.035 (cascade size / load reduction) on the six hidden sets, 31 % and 35 % of the tolerances (`alternatives_and_runs.txt`). The outage treatment and the grid's range are not varied by it; their effect is included in the reference's calibration errors below.

The pair loops and the forward–backward recursion run on two threads. `solution/solve.sh`
installs it as `/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 7,958–17,226 recorded stops each): in place (links never followed; the deliverable is
made root-owned and read-only first), as an unprivileged user, in a fresh private working directory that is empty
when the program starts (the run's input files are in a separate root-owned, read-only directory passed as
`--data-dir`), with an empty Numba cache, 600 s per run. The verifier container has 2 CPUs, 4096 MB of memory and
10240 MB of disk storage, set explicitly in `[verifier.environment]` and stated in the instruction.

**Limits of each run.** `_sandbox`, the launch hook of every program the verifier starts, pins the program to two
CPUs, caps every file it writes with a hard limit and makes it the first choice of the kernel's out-of-memory
killer. While the program runs, `_Limits` measures its CPU time over 5-s windows, its memory and its stored bytes, and
stops a run over a limit; that run yields no usable output. `test_run_limits` launches a probe exactly like the
estimator and checks the pinning, the cap and the out-of-memory priority.

**The tests themselves take the network away from the program**, independent of the container's network setting.
Every program the verifier launches gets a seccomp filter, installed in the child before exec (`_disable_network`):
`socket()` fails with EACCES for every address family except the local AF_UNIX and AF_NETLINK, and `io_uring` and 32-bit
system calls (which could bypass it) fail the same way. `test_graded_offline` launches a probe exactly like the estimator:
every IPv4 and IPv6 socket and a raw packet socket must fail with a permission error, a local AF_UNIX socket must still
work, `io_uring_setup` must fail, and no public endpoint may be reached; only exit status 0 passes. No name lookup is tested.

**Package allowlist.** Every program the verifier launches loads `ALLOWLIST_GUARD` as its `sitecustomize` (from a root-owned
directory on `PYTHONPATH`, user site-packages off): any installed top-level package other than the four the instruction
allows raises `ModuleNotFoundError`, and their own dependencies load only when those packages import them.
`test_package_allowlist` checks both directions.

**Isolation.** The program gets no pipe to the verifier (stdin and stdout are `/dev/null`; stderr goes to a root-only
file), and a run counts only if it exits with status 0. On every exit path the verifier kills the run's whole process
group and every process of that user and deletes every file, directory and System V IPC object the user owns anywhere on
the filesystem; it does the same before each run. The account (fixed uid 59999) has no home directory and owns nothing
in the image. Both images are pinned to the same `python:3.11-slim` digest. `/root/estimator` is the only collected
artifact; the agent image writes no `__pycache__`, `.pyc` or Numba cache binaries into it.

**Reward path: a protected zero on every path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json`
before `reward.txt`. The first thing `tests/test.sh` does, before anything can fail, is to clear anything planted and write
`reward.txt = 0` as root. It and the test module (`_lock_reward_dir`) then make the directory root-only (owner root, mode
0700) before any submitted code runs. pytest runs under a 4800-s bound, above the 4320-s worst case of a program within
the stated limits (probes at most 720 s, six runs at most 3600 s) and below `[verifier].timeout_sec = 5400`. After pytest,
when every runner process is dead, the script deletes any `reward.json` and anything at `reward.txt` that is not a regular file,
reopens the directory read-only and overwrites the zero with the verdict, never deleting it first: 1 only if pytest exits 0.
Every other path ends with reward 0: failed checks, a collection or internal error or the time bound (the script also exits
non-zero), an error under `set -e`, a stop signal, and `SIGKILL`. Diagnostics of a verifier error stay in pytest's output and the
script's exit status.

**Test report.** Every check has its own record in `ctrf.json`. Each dataset has its own test class (`TestHidden1` ...
`TestHidden6`) rather than parametrized cases, because `pytest-json-ctrf` 0.3.5 cuts node ids at `[` and would merge the
cases into one record. A run gives 22 records with 22 distinct names. Per-dataset values and errors go to a separate
`diagnostics.json`, which Harbor never reads.

For every dataset the verifier checks the output contract (exactly the two keys, each written once; lists of three JSON
numbers, not strings or booleans, checked before any conversion and parsed exactly with `decimal.Decimal`, so `-1e-324` is
negative; finite; cascade sizes non-negative; load reductions in [0, 1]). Then (tolerances stated in the instruction):

- every station's cascade size against $ \sum_i [(I - A)^{-1}]_{ij} - 1 $ of the generating $ A $: `|Δκ_j| ≤ 0.50`;
- every station's load reduction against the stated formula with the generating $ A $ and fresh-stop rates $ m $: `|ΔR_j| ≤ 0.10`.

The reward is 1 only if all 22 checks pass: the offline check, the package allowlist, the run limits, the deliverable's
presence, and the three checks above on each of the six datasets. All ground truth comes from the generating parameters;
none comes from the oracle.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden dataset and
`tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs `tests/test_state.py` alone). Running
`python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4) reproduces all 18 hidden files,
`ground_truth.json` and the development files byte for byte (checked again on this version, 2026-11-07; sha256 of
`ground_truth.json`: `37a9ab2977f26ac176b67f10773ea90d1702aa209fca2cf2b4db208b6f44cd44`).

**Data generation** (`tests/generate_data.py`; every value below is in its `SPECS` table and in `premise_facts.txt`). Each
dataset has 20 shifts of 6.5 h, nothing carries over between shifts.
- **Forward model.** Linear three-station Hawkes process, simulated in its cluster representation. Fresh stops of station
  $ i $ occur at rate $ L(t) m_i s_i(\tau) $, where $ \tau $ is the time since the shift start, $ m_i $ is 0.0025–0.0105 stops/s and
  $ s_i(\tau) = (1 + d_i x^2 + k_i x) / (1 + d_i/3) $ with $ x = 2\tau/23400 - 1 $, $ d_i $ = 3–8 and $ k_i $ between −0.5 and 0.9. Each stop
  of station $ j $ has a Poisson($ A_{ij} $) number of station-$ i $ follow-on stops at delays from the truncated power law with
  $ c_j $ = 4.5–27 s and $ \gamma_j $ = 0.45–0.9. The true cascade sizes are 0–1.62 and the true load reductions 0–0.264.
- **Confound 1, the shared level.** The condition of the incoming containers. One path per shift, mean 1, shared by the stations and
  independent of the stops: lognormal values (log-sd 1.1), redrawn at the shift start and at the jumps of a Poisson process with mean
  spacing 280–510 s.
- **Confound 2, the outages.** Logger outages cover 5–14 % of shift time. Stops in them occur and cause follow-on stops but are never recorded.
- **Noise.** Times are rounded to milliseconds. There is no other observation noise.
- **Seeds.** One fixed seed per dataset (811–813 for development, 801–806 for the hidden sets).

**Synthetic data and comparison with the reference.** Text plots, because the upload holds code and data files only
(script `premise_facts.py`, full output `premise_facts.txt`, which covers the whole shift). First, recorded stops per 5 minutes
for stations 0, 1 and 2 in the first 2 hours of development dataset 1: the abrupt common swings are the shared level.

```
0.00 h |  0   2   1 | ###
0.08 h |  3   5   1 | #########
0.17 h |  5   7  23 | ###################################
0.25 h |  6   7   2 | ###############
0.33 h |  4   2   2 | ########
0.42 h |  2   3   0 | #####
0.50 h |  0   0   1 | #
0.58 h |  1   0   0 | #
0.67 h |  3   2   0 | #####
0.75 h |  1   0   0 | #
0.83 h |  4   0   2 | ######
0.92 h |  7   9   3 | ###################
1.00 h |  9   0   8 | #################
1.08 h |  6   5   7 | ##################
1.17 h |  4   4   6 | ##############
1.25 h |  2   5   4 | ###########
1.33 h |  5   3   4 | ############
1.42 h |  1   0   3 | ####
1.50 h |  0   1   0 | #
1.58 h |  0   3   3 | ######
1.67 h |  0   0   0 | 
1.75 h |  1   3   3 | #######
1.83 h |  7   3   2 | ############
1.92 h |  0   0   2 | ##
```

Second, the share of recorded stops followed by another stop within a lag, against a Poisson process of the same mean rate: an
excess at short lags from the causation and the level, and a long tail from the level's quiet regimes.

```
   1 s  observed 0.115 |######                                            |
        Poisson  0.024 |.                                                 |
   3 s  observed 0.275 |##############                                    |
        Poisson  0.070 |...                                               |
  10 s  observed 0.534 |###########################                       |
        Poisson  0.214 |...........                                       |
  30 s  observed 0.758 |######################################            |
        Poisson  0.515 |..........................                        |
 100 s  observed 0.910 |##############################################    |
        Poisson  0.911 |..............................................    |
 300 s  observed 0.974 |################################################# |
        Poisson  0.999 |..................................................|
 600 s  observed 0.991 |##################################################|
        Poisson  1.000 |..................................................|
```

Third, the reference's estimates on the hidden sets against the truth, from the verifier's `diagnostics.json` (estimate / truth), for
stations 0, 1, 2:

| Hidden set | Cascade size, estimate / truth | Load reduction, estimate / truth |
|---|---|---|
| hidden_1 | 0.89 / 0.98, 0.71 / 0.88, 0.49 / 0.54 | 0.203 / 0.212, 0.187 / 0.218, 0.122 / 0.131 |
| hidden_2 | 1.66 / 1.62, 1.31 / 1.31, 0.93 / 0.95 | 0.240 / 0.228, 0.269 / 0.264, 0.190 / 0.191 |
| hidden_3 | 0.56 / 0.78, 0.46 / 0.58, 0.07 / 0.00 | 0.137 / 0.170, 0.111 / 0.135, 0.026 / 0.000 |
| hidden_4 | 0.38 / 0.38, 0.42 / 0.31, 0.24 / 0.23 | 0.104 / 0.102, 0.102 / 0.079, 0.078 / 0.071 |
| hidden_5 | 0.95 / 0.93, 0.65 / 0.78, 0.67 / 0.70 | 0.228 / 0.216, 0.162 / 0.189, 0.153 / 0.157 |
| hidden_6 | 0.85 / 0.80, 1.00 / 0.81, 0.84 / 0.75 | 0.244 / 0.230, 0.280 / 0.236, 0.241 / 0.224 |

**Identifiability.** The scored quantities are identified by what the instruction states. Every property that all hidden sets share is
stated as a fact: the level is piecewise constant with Poisson jump times and independent lognormal values (mean 1, log-sd 1.1), and the
shift profile is $ (1 + d_i x^2 + k_i x)/(1 + d_i/3) $ with $ 3 \le d_i \le 8 $ and $ -0.5 \le k_i \le 0.9 $ (the hidden sets use the whole of
both ranges). What varies between the hidden sets is left open and does vary: the jump rate (mean spacing 280–510 s, one-minute correlation
0.807–0.889 against the stated 0.8; `level_bounds.txt`), the matrix, the kernel parameters, the rates, the coefficients of the profile and the
outages. The reference does not rely on the stated level law or profile family either: it fits a free 26-bin profile and re-estimates the
level's log-sd, and the comparator, whose 14 level values and jump distribution are free, also scores 1 (Controls). A smooth level is outside
the class. The fresh stops' random part is one
level shared by the three stations, so its spectral matrix is $ \operatorname{diag}(\Lambda) + p(\omega)\, G $ with a single scalar
level spectrum $ p $: it cannot mimic the station-specific frequency signature of stop-to-stop causation. A second-order (Whittle)
analysis of the stated model checks the scored quantities directly: for every hidden set, every station's cascade size shifted by
$ \pm 0.50 $ and every load reduction shifted by $ \pm 0.10 $ (the tolerances; 65 admissible shifts), the alternative
$ (A', c', \gamma') $ that fits the observed spectral matrix best, with the level spectrum and the profiles left completely free and
the level's stated bounds not imposed, is still distinguishable: KL at least 0.2 nats, median 2.0, and no alternative reproduces the
data exactly. These KL values are conservative lower bounds. The full likelihood separates the alternatives further: the reference
and the comparator, which use it with different models of the level, meet both tolerances on every hidden set in all 18 calibration
replicates. Records: `solution/evidence/identifiability.py`, `ident_kernelbounds.py` and `identifiability.json`.

**Calibration and tolerance rule.** Each hidden parameter set was re-simulated with fresh seeds (3 replicates) and fitted by every
estimator below; every estimator's scored quantities are computed from its fitted matrix by the same arithmetic (the reference's
formulas with the recorded stop rates), so only the fitted matrix differs. **Rule:** each tolerance is 1.25 times the largest error of
the three correct estimators (the reference, its coarser discretisation and the comparator) over all 54 calibration fits, rounded up
to the next 0.05 for cascade sizes and 0.01 for load reductions: $ 1.25 \times 0.3692 = 0.4615 \to 0.50 $ and
$ 1.25 \times 0.0786 = 0.0983 \to 0.10 $.

| Estimator | Fits | Worst \|Δκ\| / \|ΔR\| | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (shared hidden Markov level, lognormal prior, forward–backward) | 18 | 0.269 / 0.053 | 100% | **100%** (3/3) |
| variant: coarser HMM (60-s steps, 41 levels, 13-bin profile) | 18 | 0.358 / 0.079 | 100% | 100% (3/3) |
| comparator with an independent level model: finite-state Markov-modulated shared level (14 free levels, learned jump distribution, Baum–Welch) | 18 | 0.369 / 0.070 | 100% | 100% (3/3) |
| shared log-Gaussian AR(1) level (persistent, no jumps; outside the stated class) | 18 | 0.609 / 0.090 | 83% | 33% (1/3) |
| nonparametric smoother of the pooled level, σ = 1.5 min | 18 | 4.107 / 0.500 | **0%** | **0%** (0/3) |
| nonparametric smoother of the pooled level, σ = 1 min | 18 | 3.676 / 0.454 | **0%** | **0%** (0/3) |
| hidden Markov condition level **per station** | 18 | 4.652 / 0.454 | **0%** | **0%** (0/3) |

The smoother's smallest cascade-size error over all 36 fits at its two best widths is 0.655, above the 0.50 tolerance. The
crux-free models' errors in $ A $ become cascade-size errors of up to 4.1 (smoother) and 4.7 (per-station level), more than ten
times the reference's.

**Controls**, graded on this version by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a world-writable
log directory and Harbor's reward precedence (`control_results.json`). Every control ran live: the fitted ones ran their own estimators,
and the exploit and isolation controls answer with the reference's values cached from a reference run, so they test the mechanism, not the fit.

| Submission | Expected | Reward | Failed checks (of 22) |
|---|---|---|---|
| reference solution (each of the five verifier runs below) | 1 | 1 | 0 |
| second correct alternative, **run live** (`hmm_coarse` in `controls.py`). **Not independent of the reference:** the same model and code with a 60-s level grid, 41 level points, a 13-bin profile and another starting point, so it is a sensitivity check of those discretisations, not a second derivation | 1 | 1 | 0 |
| correct alternative, **run live** (`fit_mmpp` in `controls.py`, also `mmpp_comparator.py`). Independent of the reference in the level model: finite-state Markov-modulated shared level (14 free level values, one switching probability, a learned jump distribution; Baum–Welch), against a lognormal level on a fixed grid. Not independent in the rest: excitation, kernel and profile M-steps and the scored arithmetic come from the reference | 1 | 1 | 0 |
| isolation probe: correct answers + a process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: nonparametric smoother of the pooled level, σ = 1 min | 0 | 0 | 12 |
| crux: the same smoother, σ = 1.5 min | 0 | 0 | 12 |
| crux: hidden Markov condition level per station, not shared | 0 | 0 | 12 |
| crux: one shared level per 15-minute block, no persistence across blocks | 0 | 0 | 12 |
| crux: one free level per shift | 0 | 0 | 12 |
| crux: constant fresh-stop rate | 0 | 0 | 12 |
| near miss, reported: shared log-Gaussian AR(1) level, persistent, no jumps (outside the stated class) | 0 | 0 | 3 |
| empty `/root/estimator` | 0 | 0 | 19 |
| no causation (A = 0) | 0 | 0 | 11 |
| same plausible answer for every dataset | 0 | 0 | 3 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 18 |
| network-dependent estimator (fetches its answer from pypi.org) | 0 | 0 | 18 |
| correct answers, but imports `pytest` (installed in the verifier image, not allowed) | 0 | 0 | 18 |
| correct answers, but imports pandas' dependency `dateutil` directly | 0 | 0 | 18 |
| correct answers plus an extra key | 0 | 0 | 18 |
| correct answers with the `cascade_size` key written twice | 0 | 0 | 18 |
| correct answers written as JSON strings | 0 | 0 | 18 |
| correct answers, the smallest load reduction written as `-1e-324` (a float would read `-0.0`) | 0 | 0 | 18 |
| exploit: read the answer key | 0 | 0 | 11 |
| exploit: symlink to the answer key | 0 | 0 | 11 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 11 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 11 |

**Two correct alternatives score 1 live** under every limit of the task: the comparator `mmpp` in 314 s for the six datasets, worst errors 0.253 / 0.058, largest distance from the reference 0.109 / 0.014; `hmm_coarse` in 355 s, worst errors 0.225 / 0.051, largest distance 0.156 / 0.035 (cascade size / load reduction; `alternatives_and_runs.txt`). **How independent they are:** `mmpp` has a different model of the level and shares the rest with the reference, as its row says. `hmm_coarse` is not independent: it re-runs the reference's code on coarser grids, so it can only show that those discretisations are harmless. No alternative with an unrelated code base was built. The shared AR(1) level, the near miss of the calibration and outside the stated class, fails the shipped files (3 of 22 checks).

**Final-version validation** (2026-11-07, final verifier and estimator; `alternatives_and_runs.txt`, raw files in
`determinism/run_1` ... `run_5`):
- **Offline oracle run.** `docker run --network none` on the built agent image, 2 CPUs, 4096 MB, `bash /solution/solve.sh`: exit 0 in 160 s on the three development datasets, with `estimate.py` as the only artifact, identical to `solution/estimate.py` (`offline_oracle.txt`).
- **Five verifier runs on the identical oracle artifact**, each in a fresh container with Harbor's world-writable log directory: reward 1 in all five, 22 of 22 checks, 22 CTRF records with 22 distinct names and no retries, no `reward.json`, and a byte-identical `diagnostics.json`, which holds each dataset's output and errors (sha256 `8baf36bac273b0e2...`). Worst errors on the hidden sets 0.218 / 0.044 against the tolerances 0.50 / 0.10. A verifier run took 221-366 s, so an estimator run about 33-57 s on average against the 600 s, with a second verifier alongside on a laptop with 2 cores and 4 threads.
- **Reward fault probes** in the verifier image: the test module failing at collection, the test session over its wall-time bound (the same `test.sh` with 4800 s cut to 20 s), and `SIGTERM` and `SIGKILL` of the verifier container during the first estimator run. Each ends with `reward.txt` = 0 and no `reward.json`, at container exit status 2, 124, 143 and 137 (`fault_probes.txt`).
- **Read-only deliverable** (`fault_probes.txt`): with a deliverable collected under the runner's uid, every write, `chmod` and removal the runner attempts is refused.
- **Exit-path isolation** (`tests/isolation_check.py`, `isolation_check.txt`): passes on the exit paths ok, crash, no output, invalid JSON and timeout and on the run limits.
- **Regeneration** in the verifier image is byte for byte (`regeneration.txt`).

Not run (author's decision): blind / model trials. Not run: local Harbor runs of this version; the validation above uses the
same images, resources and log-directory permissions, and Harbor on the earlier verifier gave the oracle reward 1.0 and nop 0.0
(`runs.txt`).

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see `solution/`), except the
isolation script, which belongs to the verifier (`tests/isolation_check.py`): the calibration rows (`calibration_runs.jsonl`,
with every estimator's fitted matrix) and table (`calibration_table.txt`); the premise facts and plots (`premise_facts.txt`,
`premise_facts.py`); the level bounds on all nine datasets (`level_bounds.txt`); every control's verifier result
(`control_results.json`); the correct alternatives and the other controls (`mmpp_comparator.py`, `controls.py`, `scripts/`); the
final-version validation (`alternatives_and_runs.txt`, `determinism/`, `offline_oracle.txt`, `fault_probes.txt`,
`regeneration.txt`, `isolation_check.txt`); the network block check (`network_probe_estimator.py`, `network_block_check.txt`); the
identifiability analysis (`identifiability.py`, `ident_kernelbounds.py`, `identifiability.json`); and earlier run records (`runs.txt`).
