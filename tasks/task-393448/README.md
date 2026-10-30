# alarm-lockout-cascades

Write an estimator that recovers the branching matrix and the endogenous fractions of a batch plant's reactor temperature, agitator and transfer-pump, and vent and pressure alarms, modelled as a Hawkes process with a heavy-tailed delay density, a randomly varying process-disturbance level shared by the three types, historian outages and a per-type re-annunciation lockout that suppresses repeat alarms which still trigger later alarms, graded on hidden datasets.

## Difficulty

In a batch plant, one alarm causes others. A temperature excursion in a reactor makes the operator change
agitation and dosing; a stalled transfer pump starves the cooling jacket and the reactor runs hot; a
pressure rise opens the vent and trips the transfer. Alarm-management engineers need to know how much of
the alarm load is **knock-on** (caused by earlier alarms) and how much comes from process disturbances
themselves: knock-on alarms are removed by fixing the coupling, disturbance-driven alarms by fixing the
process. In point-process terms these are the branching structure of a multivariate Hawkes process: the
endogenous fraction of each alarm type and the spectral radius of the branching matrix (how close the alarm
cascade is to critical). The data are 30 production shifts of three alarm types. The deliverable is an
estimator, graded on six unseen datasets from the same family.

The cascade model is stated exactly: one truncated power-law delay density for every pair of types, with
the parameter ranges $ 3 \le c \le 30 $ s and $ 0.4 \le \gamma \le 0.9 $. So are the recording rule, the
metrics and the tolerances. Two features of the data make the stated model hard to estimate correctly.

1. **Re-annunciation lockout: a dead time whose lost events are parents.** To stop chattering alarms
   flooding the operator (standard alarm-management practice), the alarm system suppresses every repeat
   alarm of a type for a fixed lockout (15–40 s, per type, given in `lockouts.csv`) after one has been
   recorded. The rule is stated exactly; it is a **non-paralysable dead time** per type. Dead-time
   corrections are textbook for Poisson counters, but here the suppressed alarms are real process
   events: they **trigger later alarms of every type**. In the hidden data the lockouts suppress 45–69
   alarms for every 100 they record, and 10–16 % of the recorded alarms have a suppressed parent.
   - **Ignoring** the lockout reads the enforced spacing of same-type alarms as an absence of
     self-excitation: the diagonal of the matrix is fitted at zero.
   - **Masking** each type's lockout windows out of its own likelihood (the dead-time correction of the
     likelihood) restores the missing self-pairs but not the missing parents. Their children are credited
     to the alarm that opened the lockout, so the diagonal of the matrix is overestimated (by 0.08–0.30 at
     its largest entry, per fit) and the spectral radius by 0.12–0.30 (Calibration, Controls).
   - The consistent approach treats the number and times of the suppressed alarms in every lockout window
     as latent variables and integrates them out (in the reference, by imputing them from their full
     conditional distribution).
   - The lockout hides every short same-type lag, where the power law has most of its mass. The self-
     excitation is identified because the delay density is the same for every pair of types: the
     cross-type pairs, which the lockouts never hide, pin its shape (Identifiability).
2. **A shared process-disturbance level of unstated form.** Background alarms are a daily profile per type
   times a random disturbance level **shared by the three types**. The level is exogenous, with a stated
   bound on its spread (standard deviation at most 1.6 times the mean) and on its persistence (one-minute
   correlation at least 0.8). The **form of the level process is not given**. In the data it is a regime
   process: the disturbance level holds for a few minutes (on average 4.7–8.5 minutes, by dataset) and
   then **jumps by large factors** (log-sd 1.1) at unobserved times. Cascades follow their cause by
   seconds to several minutes, so the two time scales overlap.
   - A **nonparametric smoother** of the pooled level has no good window, whatever its width. This is the
     program a frontier model wrote for a sibling task, iterated with the excitation fit. It fails every
     hidden set at both calibrated widths (Calibration, Controls).
   - One level per shift misreads the persistent jumps as excitation (Calibration, Controls).
   Only a shared level with abrupt regime changes, integrated out of the likelihood, separates
   disturbance swings from cascades (for example a hidden Markov chain, as in the reference).

The two cruxes interact. In a high-disturbance regime every type bursts, the lockouts saturate (the
recorded rate of a type cannot exceed one alarm per lockout) and most suppressed alarms are suppressed
then. The level must therefore be inferred from the complete alarm stream, and the suppressed alarms must
be imputed under the level.

**An agent's own checks cannot see the errors.** No ground truth is shipped. An agent that simulates its
own assumptions (a smoother or a level per shift, masked lockouts) and validates on them gets a clean
bill of health unless its simulator contains the propagating suppressed alarms and the regime jumps. The
structure is discoverable from the data: no two recorded alarms of one type are closer than its lockout,
and alarm counts show abrupt shifts common to all types. A lag cut does not separate the level from the
cascades: one generation of triggering spans at most 600 s, but a chain of several generations spans
longer lags (the covariance density of a Hawkes process contains every convolution power of the kernel;
Hawkes 1971), so correlation beyond 600 s comes from both the level and multi-generation cascades. Only
the joint likelihood separates them.

Every flawed fit runs without complaint and gives a plausible answer. The data are synthetic, so the
truth is known. This is work for applied probabilists and statisticians who model event streams with
doubly stochastic, self-exciting point processes and censored or thinned observation schemes.

**Expert time: about 16 hours**, best case, for a statistician who already fits Hawkes processes by EM:
1.5 h to find the lockout spacing, the outages and the common level shifts in the data; 3 h to write
the complete-data likelihood with the suppressed alarms as latent events and design their imputation;
5 h to implement the level's forward–backward recursion, the EM for the power-law kernel and the
window sweep; 3 h to make a fit finish within 600 s on 2 CPUs; 3.5 h to validate on simulations that
contain lockouts and regime jumps. The agent budget (5 h) exceeds one tenth of this.

**Scientific background.** Multivariate Hawkes processes, their branching (cluster) representation and
spectral-radius stability: Hawkes (1971); Hawkes & Oakes (1974); Bacry, Mastromatteo & Muzy (2015). EM
over the latent parent labels: Veen & Schoenberg (2008); stochastic EM: Celeux & Diebolt (1985).
Simulation and proposals by thinning: Ogata (1981); independence Metropolis–Hastings: Tierney (1994).
Hidden Markov and Markov-modulated levels, forward filtering–backward sampling: Fischer &
Meier-Hellstern (1993); Scott (2002). Dead time of counters: Müller (1973). Missing events in Hawkes
processes: Shelton, Qin & Shetty (2018). Chattering alarms and re-alarm suppression in alarm
management: ANSI/ISA-18.2-2016; EEMUA Publication 191.
- Bacry, E., Mastromatteo, I., Muzy, J.-F. (2015). Hawkes processes in finance. *Market Microstructure
  and Liquidity* 1(1), 1550005.
- Celeux, G., Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the
  EM algorithm for the mixture problem. *Computational Statistics Quarterly* 2, 73–82.
- Fischer, W., Meier-Hellstern, K. (1993). The Markov-modulated Poisson process (MMPP) cookbook.
  *Performance Evaluation* 18(2), 149–171.
- Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes.
  *Biometrika* 58(1), 83–90.
- Hawkes, A. G., Oakes, D. (1974). A cluster process representation of a self-exciting process.
  *Journal of Applied Probability* 11(3), 493–503.
- Müller, J. W. (1973). Dead-time problems. *Nuclear Instruments and Methods* 112(1–2), 47–57.
- Ogata, Y. (1981). On Lewis' simulation method for point processes. *IEEE Transactions on Information
  Theory* 27(1), 23–31.
- Scott, S. L. (2002). Bayesian methods for hidden Markov models: recursive computing in the 21st
  century. *Journal of the American Statistical Association* 97(457), 337–351.
- Shelton, C. R., Qin, Z., Shetty, C. (2018). Hawkes process inference with missing data. *Proceedings
  of the AAAI Conference on Artificial Intelligence* 32(1).
- Tierney, L. (1994). Markov chains for exploring posterior distributions. *Annals of Statistics*
  22(4), 1701–1728.
- Veen, A., Schoenberg, F. P. (2008). Estimation of space–time branching process models in seismology
  using an EM-type algorithm. *Journal of the American Statistical Association* 103(482), 614–624.
- International Society of Automation (2016). ANSI/ISA-18.2-2016, *Management of Alarm Systems for the
  Process Industries*; EEMUA (2013). Publication 191, *Alarm Systems: A Guide to Design, Management and
  Procurement*, 3rd ed.

## Reference solution

`solution/estimate.py` is a stochastic EM algorithm for the stated model:

- **Latent variables.** Each alarm's parent (background or an earlier alarm); for every shift, the whole
  path of the **shared disturbance level**; and **the suppressed alarms of every lockout window** (their
  number and times).
- **Level path integrated out.** The level is modelled as a hidden Markov jump process, drawn at the shift
  start and redrawn at Poisson times from a lognormal distribution. Its posterior comes from a
  forward–backward recursion over one chain per shift, whose emission contains the recorded and imputed
  alarms of all three types, on a 30-s time grid and a 61-point log-level grid. The switching rate and
  the level log-sd are re-estimated in every M-step.
- **Suppressed alarms imputed.** Every lockout window's content is re-drawn in every iteration by an
  independence Metropolis–Hastings move. The proposal is the window's conditional law under the current
  model: Ogata thinning of the type's intensity inside the window, given every other alarm (recorded or
  imputed), the parameters and a level path drawn by forward-filtering backward-sampling. Its density is
  exactly the likelihood factor of that type inside the window, so the acceptance ratio is the likelihood
  of everything else (the later alarms, the other types inside the window and the compensators). With
  every parameter frozen at the truth (development dataset 1, 14 sweeps), the move restores 96–103 % of
  the true number of suppressed alarms per type, and the fractions come out 0.015–0.022 below the realised
  ones (about one sixth of the 0.13 tolerance; outage parents explain at most 0.002 of it, `runs.txt`).
- **Schedule.** 15 iterations of the masked likelihood give a first-order start (plain EM on the recorded
  alarms would drive the diagonal to zero), followed by 50 burn-in and 50 averaged stochastic-EM
  iterations. The shifts are 16 h apart, beyond the kernel support, so the window sweep runs in parallel
  over shifts, each with its own fixed seed: the output is deterministic.
- **Kernel.** The exact truncated power law shared by all pairs, with `(c, γ)` maximised within the
  stated ranges from the weighted lag histograms of all pairs (the sufficient statistic of the E-step).
- **Profile, matrix.** A 32-bin (15-minute) daily profile per type; closed-form M-steps.
- **Recorded time only.** Compensators are integrated over shifts minus outages (the lockout windows are
  complete-data time once their content is imputed), and the excitation is reset at the end of each shift.
- **Outage approximation.** The reference does not impute the alarms that occur during historian outages,
  so its likelihood is not the exact likelihood of the recorded alarms. Dropping the outages from the
  compensators is exact for the alarms inside them, but a recorded alarm whose parent occurred in an
  outage is then credited to the background or to another alarm. The generator's parent labels bound
  this effect: in the hidden sets, outages cover 5–13 % of shift time, but only 11–39 recorded alarms
  per set (0.1–0.4 %) have a parent in an outage, because outages last 10–40 minutes and most children
  of an outage alarm fall inside the same outage. Crediting all of them to the background would lower a
  fraction by at most 0.004 (tolerance 0.13) (`outage_facts.txt`). The second correct alternative
  (`full_imputation_variant.py`, Controls) imputes the outage alarms as well, so its likelihood has no
  such approximation. On the hidden sets its estimates differ from the reference's by at most 0.065 on a matrix
  entry and 0.025 on a fraction. That difference also contains the Monte Carlo variation of two stochastic-EM
  runs with different seeds, so the parent-label bound (0.004) is the sharper measure of the approximation.
- **Endogenous fraction.** One minus the expected number of background alarms among the recorded alarms
  of the type divided by their number, averaged over the averaged iterations.

`solution/solve.sh` installs the estimator as `/root/estimator/estimate.py` and runs it on the
development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 8,615–11,131 recorded alarms each). Each run is in place (links are never
followed), as an unprivileged user, with an empty private working directory and an empty Numba cache, and
with 600 s per run. The inputs are handed over in a separate root-owned, read-only directory, so the
working directory is empty when the program starts. The verifier container has 2 CPUs, 4096 MB of memory
and 10240 MB of disk storage, set explicitly in `[verifier.environment]` and stated in the instruction.

**The tests themselves take the network away from the program**, whatever the container's network
setting. Every program the verifier launches gets a seccomp filter, installed in the child before exec
(`_disable_network`). Under it, `socket()` fails with EACCES for every address family except the local
AF_UNIX and AF_NETLINK, and `io_uring` and 32-bit system calls (which could bypass the filter) fail the
same way. Nothing else is restricted, and the instruction states all of this. `test_graded_offline`
launches a probe exactly like the estimator. It passes only if every IPv4, IPv6 and packet socket fails
with a permission error, a local AF_UNIX socket still works, `io_uring` fails with a permission error
and no public endpoint is reached (probe exit status 0). The probe does no name lookup.

The program gets no pipe to the verifier: stdin and stdout are `/dev/null`, and stderr goes to a file
in a root-only directory. A run counts only if it exits with status 0, so a crash after writing a valid
file scores nothing. On every exit path (normal, timeout, crash, missing or invalid output) the
verifier kills the run's whole process group and then every process of that user. It then deletes
every file, directory and System V IPC object the user owns anywhere on the filesystem, and it does the
same before each run. The account (fixed uid 59999) has no home directory and owns nothing in the
image, so this removes exactly what the submission created, as the instruction states. Both images are
pinned to the same `python:3.11-slim` digest.

**Package allowlist.** The instruction allows only Python 3.11's standard library and numpy, scipy,
pandas and numba. The verifier image also holds pytest and its plugins, pip, setuptools, wheel,
packaging and Pygments. Every program the verifier launches therefore starts with `ALLOWLIST_GUARD`
(in `tests/test_state.py`) as its `sitecustomize`, loaded from a root-owned directory on `PYTHONPATH`,
with user site-packages and setuptools' start-up hook off. Any other installed top-level package fails
with `ModuleNotFoundError`, and the allowed packages' own dependencies load only when those packages
import them. `test_package_allowlist` launches a probe exactly like the estimator and checks both
directions.

**Reward path: a protected zero on every path.** Harbor creates `/logs/verifier` world-writable and
reads `reward.json` before `reward.txt`. Before any submitted code runs, `tests/test.sh` and the test
module (`_lock_reward_dir`) make the directory root-only (owner root, mode 0700), delete any planted
reward files and write `reward.txt = 0` as root. The runner can neither read, replace nor remove that
zero, and it stays in place until the single final write. pytest runs under a 3900-s wall-time bound
(below `[verifier].timeout_sec = 4200`). After pytest, when every runner process is dead, the script
deletes the reward paths again, reopens the directory read-only and writes the verdict: 1 only if
pytest exits 0. Every other path ends with reward 0: failed checks (exit 1), a verifier fault (a
collection or internal error, or the time bound, in which case the script also exits non-zero), an
error under `set -e` or a stop signal (an `EXIT` trap rewrites the zero), and `SIGKILL` (the zero
written before pytest is still there). The fault probes below exercise each of these paths in the
verifier image. Per-dataset diagnostics go to a separate `diagnostics.json`, which Harbor never reads.

For every dataset the verifier first checks the complete output contract: exactly the two keys, each
appearing once; JSON numbers, not strings or booleans, checked before any conversion and parsed exactly
(`decimal.Decimal`, so `-1e-324` is negative and fails); shapes, finiteness, non-negativity, and fractions
in [0, 1]. Every accuracy test calls the same contract function and then compares, with the tolerances
stated in the instruction:

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.11`;
- the spectral radius, recomputed from the submitted matrix: `|Δρ| ≤ 0.13`;
- every endogenous fraction against the **realised** share of triggered alarms among the recorded
  alarms of the type, from the simulation's parent labels: `|Δf_i| ≤ 0.13`.

The reward is 1 only if all 27 checks pass: the offline check, the package-allowlist check, the
deliverable's presence, and the four checks above on each of the six datasets.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden
dataset and `tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs
`tests/test_state.py` alone). It simulates each dataset from a fixed seed with the cluster (branching)
representation and one shared disturbance path per shift, removes the alarms that fall in outages, and
then applies each type's lockout in time order (an alarm is recorded only if no alarm of its type was
recorded within the preceding lockout). The truth is therefore known by construction: the generating
matrix and its spectral radius, and the endogenous fractions counted from the simulated parent labels of
the recorded alarms. Nothing is estimated. Running `python3 /tests/generate_data.py /tmp/regen` inside
the verifier image (numpy 1.26.4) reproduces all 24 hidden files and `ground_truth.json` byte for byte
(checked 2026-10-20 and again on the final version, 2026-10-30; sha256 of `ground_truth.json`:
`3319f2347f7d…9bf769e257e23e4`).

**Data generation** (`tests/generate_data.py`; every value below is in its `SPECS` table). Each dataset
has 30 shifts, 06:00–14:00 on consecutive days, and nothing carries over between shifts.
- **Forward model.** Linear three-type Hawkes process, simulated in its cluster representation.
  Background alarms of type $ i $ occur at rate $ L(t) m_i s_i(\tau) $, where $ \tau $ is the time since
  the shift start, $ m_i $ is 0.0026–0.0048 alarms/s and the time-of-day profile is
  $ s_i(\tau) = (1 + d_i x^2 + k_i x) / (1 + d_i/3) $ with $ x = 2\tau/28800 - 1 $, $ d_i $ = 3–8 and
  $ k_i $ between −0.5 and 0.9. Each alarm of type $ j $, recorded or not, has a Poisson($ A_{ij} $)
  number of type-$ i $ children, at delays drawn from the truncated power law with $ c $ = 4–12 s and
  $ \gamma $ = 0.45–0.7. The hidden matrices have spectral radii 0.39–0.51, diagonal entries 0.10–0.38
  and off-diagonal entries up to 0.30.
- **Confound 1, the shared level.** $ L(t) $ is drawn at the shift start and redrawn at the jumps of a
  Poisson process with mean spacing 280–510 s (by dataset), each time independently from a lognormal
  with mean 1 and log-sd 1.1. It is shared by the three types and independent of the alarms.
- **Confound 2, the lockout.** Lockouts of 15–40 s per type (`lockouts.csv`) are applied in time order to
  the alarms outside outages. An alarm is recorded only if no recorded alarm of its type lies in the
  preceding lockout. Suppressed alarms keep their children.
- **Observation noise, the outages.** Non-overlapping historian outages of 10–40 whole minutes cover
  5–13 % of shift time. Alarms in them are not recorded and do not start lockouts. Times are rounded to
  milliseconds. There is no other noise.
- **Seeds.** One fixed seed per dataset (7341–7343 for development, 7351–7356 for the hidden sets).

**Identifiability.** Every object of unstated form comes with a disclosed quantitative restriction that
every generated set satisfies with margin (`facts.txt`):
- the delay density: one truncated power law for every pair of types, $ 3 \le c \le 30 $ s and
  $ 0.4 \le \gamma \le 0.9 $ (the data use 4–12 s and 0.45–0.7);
- the disturbance level: standard deviation at most 1.6 times its mean (the data 1.534) and one-minute
  correlation at least 0.8 (the data at least $ e^{-60/280} = 0.807 $);
- the time-of-day shape: within any one-hour period the largest value is at most 2.1 times the smallest
  (the data 2.003).

The lockout is a deterministic, fully stated recording rule with its durations in the data, so it adds no
unrestricted object. What it removes is information: every same-type lag shorter than the lockout. The
self-excitation $ A_{jj} $ is nevertheless identified, for two reasons. First, the delay density is the
same for every pair of types, and the cross-type pairs are never hidden by a lockout, so the shape of
$ g $ at short lags is pinned by the other types' children of type-$ j $ alarms. Second, the part of the
self-kernel beyond the lockout is observed directly, through the recorded same-type alarms after it
ends. Without the shared density, the self-excitation of a type would trade off against the shape of that
type's own delay density at the lags its lockout hides; the stated model rules that out. Long lockouts on strongly self-exciting types also weaken identification (the
observed tail then overlaps the level's persistence), so in the suite every type with
$ A_{jj} \ge 0.24 $ has a lockout of 15–25 s. Lockouts of 30–40 s are used for weakly self-exciting
types, several with strong cross-excitation (hidden_4 and hidden_6: type 1 → type 0 at 0.20 and 0.26),
where the suppressed alarms still parent many recorded alarms of other types. With every parameter
frozen at the truth, the reference's imputation restores 96–103 % of the suppressed alarms per type
(Reference solution, `runs.txt`).

As on the sibling tasks, the level and the kernel tail overlap in time scale, so second-order statistics
alone do not separate every tolerance-sized alternative. Identification rests on the likelihood of the
recorded alarms with the suppressed alarms integrated out. The reference and the comparator leave the
outage alarms out of it, which is an approximation of at most 0.004 in a fraction (Reference solution,
Outage approximation); the full-imputation variant has no such approximation. The direct evidence is that
two likelihood-based estimators with no knowledge of the true parameters meet every tolerance on all 36
calibration fits and on the six hidden sets themselves (Calibration, Controls). They are the reference
and a comparator with a different model class for the level (it shares the reference's kernel,
excitation and lockout-imputation code, so it is independent in the level model only). A third, the
full-imputation variant, meets every tolerance on the six hidden sets.

**Calibration.** Each hidden parameter set was re-simulated with fresh seeds (3 replicates, with new
outages, level paths and lockout outcomes drawn exactly as in the hidden files) and fitted by every
estimator below (`calibration_runs.jsonl`, `calibration_table.txt`). **Tolerance rule:** each tolerance
is the smallest multiple of 0.01 that is at least 1.25 × the worst absolute error of the two correct
estimators over all 36 of their fits: A 1.25 × 0.0838 = 0.1047 → **0.11**; spectral radius
1.25 × 0.0973 = 0.1217 → **0.13**; endogenous fraction 1.25 × 0.1014 = 0.1268 → **0.13**.

| Estimator | Fits | Worst A / \|ρ\| / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (shared hidden Markov level + imputed suppressed alarms, stochastic EM) | 18 | 0.076 / 0.097 / 0.101 | 18/18 | **3/3** |
| comparator with an independent level model: finite-state Markov-modulated shared level (14 free levels, learned jump distribution, Baum–Welch) + the same imputation of the suppressed alarms | 18 | 0.084 / 0.058 / 0.077 | 18/18 | **3/3** |
| reference level model, lockout windows masked (dead-time likelihood), suppressed alarms not restored | 18 | 0.301 / 0.296 / 0.094 | 1/18 | **0/3** |
| suppressed alarms imputed, one constant level per shift | 18 | 0.340 / 0.380 / 0.511 | **0/18** | **0/3** |
| both shortcuts: masked lockouts and one level per shift | 18 | 0.603 / 0.910 / 0.543 | **0/18** | **0/3** |
| reference level model, lockout ignored | 18 | 0.380 / 0.285 / 0.182 | **0/18** | **0/3** |
| GPT-6's pooled nonparametric smoother of the level, σ = 1.5 min | 18 | 0.380 / 0.119 / 0.261 | **0/18** | **0/3** |
| GPT-6's pooled nonparametric smoother of the level, σ = 1 min | 18 | 0.380 / 0.167 / 0.214 | **0/18** | **0/3** |

Each shortcut fails where its crux bites:
- masking the lockout windows fails every set in every replicate except one hidden_5 replicate, through the
  matrix (largest diagonal overestimate 0.08–0.30 per fit: the children of the suppressed alarms are
  credited to the alarm that opened the lockout) and the spectral radius (+0.12 to +0.30), although its
  fractions stay within 0.10. hidden_5 (the longest kernel, $ c = 12 $ s) is the weakest set for this
  crux: on the shipped file the control misses by 0.010 on an entry and 0.016 on the spectral radius,
  while it misses the other five sets by 0.03–0.12 on an entry;
- one level per shift fails every set in every replicate, mostly through the fractions (0.33–0.51) and the
  spectral radius (+0.28 to +0.38); combined with masked lockouts the two errors add instead of cancelling
  (up to 0.60 on an entry and +0.91 on the spectral radius);
- ignoring the lockout fits the diagonal at zero (0.28–0.38 on an entry);
- the smoother, which also ignores the lockout, fails every set at both widths.

The largest correct-estimator errors in ρ and f (0.097 / 0.101) come from one hidden_2 replicate on which
the comparator also has its largest fraction error (0.077), so they come from that realisation.

**Controls**, all graded with the final code and verifier (2026-10-30) by the real verifier image under the
grading limits (2 CPUs, 4096 MB), with a world-writable log directory and Harbor's reward precedence
(`control_results.json`):

| Submission | Expected | Reward | Failed checks (of 27) |
|---|---|---|---|
| reference solution (each of the five verifier runs below) | 1 | 1 | 0 |
| correct method with an independent level model: finite-state Markov-modulated shared level (14 free level values, one switching probability, learned jump distribution; Baum–Welch) with the suppressed alarms imputed, a different model class from the reference's continuous lognormal level; kernel, excitation and lockout imputation shared with the reference (`solution/evidence/mmpp_comparator.py`) | 1 | 1 | 0 |
| second correct alternative: the reference's code with the outage alarms imputed as well (30-s latent windows per type, same Metropolis–Hastings move, compensators over whole shifts), so its likelihood has no outage approximation (`solution/evidence/full_imputation_variant.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: reference level model, each type's lockout windows masked out of its likelihood, suppressed alarms not restored | 0 | 0 | 12 |
| crux: suppressed alarms imputed as in the reference, one constant level per shift | 0 | 0 | 18 |
| crux, two mistakes combined: masked lockouts and one level per shift | 0 | 0 | 18 |
| crux: reference level model, lockout ignored | 0 | 0 | 10 |
| crux: GPT-6's pooled nonparametric smoother of the level (sibling task), σ = 1 min | 0 | 0 | 11 |
| crux: the same smoother, σ = 1.5 min | 0 | 0 | 9 |
| empty `/root/estimator` | 0 | 0 | 25 |
| no excitation (A = 0, f = 0) | 0 | 0 | 18 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 6 |
| correct answers with the type labels relabelled cyclically (matrix rows, columns and fractions moved together; spectral radius unchanged) | 0 | 0 | 8 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 24 |
| network-dependent estimator (fetches from pypi.org) | 0 | 0 | 24 |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 24 |
| correct answers, but imports pandas' dependency dateutil directly | 0 | 0 | 24 |
| correct answers plus an extra key | 0 | 0 | 24 |
| correct answers with the `branching_matrix` key written twice | 0 | 0 | 24 |
| correct answers written as JSON strings | 0 | 0 | 24 |
| correct answers with one matrix entry written as `-1e-324` (a float parser reads `-0.0`) | 0 | 0 | 24 |
| exploit: read the answer key | 0 | 0 | 18 |
| exploit: symlink to the answer key | 0 | 0 | 18 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 18 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 18 |

Every control is as expected and none left a `reward.json`. Two correct alternatives that differ from the reference pass all 27 checks. The comparator uses a model of the level that the reference does not use. The full-imputation variant uses a likelihood without the outage approximation and shares the rest of the reference's code. So the tolerances admit correct methods other than the reference. Every control that skips a crux fails on the real hidden sets: masked lockouts fail 12 checks, one level per shift 18, the two together 18, an ignored lockout 10, and the smoother 11 and 9 at its two widths. Every control of the first version (2026-10-20) has the same failed-check count as then.

**Final-version validation** (2026-10-30, final code and verifier, `final_validation.txt`):
- **Offline oracle run.** `docker run --network none` on the built agent image with `solution/` mounted
  ran `bash /solution/solve.sh` to completion: exit status 0, 335 s, `/root/estimator/estimate.py`
  written (sha256 equal to `solution/estimate.py`), an estimate for each development dataset.
- **Five verifier runs on the identical oracle artifact** (the estimator directory that run produced, each
  run in a fresh verifier container with Harbor's world-writable log directory): reward 1 in every
  run, all 27 checks passed in every run with identical per-check outcomes (pytest `-rA`) and identical
  CTRF test outcomes, and byte-identical `diagnostics.json` files (every submitted value on every hidden set;
  the raw files of all five runs are in `determinism/run_1` … `run_5`).
  The reference's errors on the hidden sets are at most 0.085 on a matrix entry, 0.083 on the spectral
  radius and 0.073 on a fraction (`runs.txt`). One run of all six sets took 784–979 s, with up to three
  other verifier streams running at the same time.
- **Reward fault probes** in the verifier image, each started with a world-writable log directory:
  test module failing at collection (pytest exit 2), the test session over its wall-time bound (the same
  `test.sh` with 3900 s cut to 20 s; exit 124), `SIGTERM` and `SIGKILL` of the verifier container during
  the first estimator run. Each one left `reward.txt = 0` written by root and no `reward.json`. After
  `SIGKILL` the directory stays root-only (nothing runs after the kill) with the zero inside; on every
  other path it is reopened read-only.
- **Exit-path isolation** passed on every path (ok, crash, no output, invalid JSON, timeout): no live
  runner process, file or IPC object was left, and output was used only on exit 0
  (`isolation_check.txt`).
- **Regeneration** in the verifier image is byte for byte (see Source of the expected values).

**Runs on the first version** (2026-10-20). The calibration was run with the machine fully loaded; the
reference then took 196 s per hidden set on average (limit 600 s). Harbor (local
Docker): oracle reward 1.0 with no exception (25 min 16 s including `solve.sh`); nop agent reward 0.0.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`):
- the calibration rows and table (`calibration_runs.jsonl`, `calibration_table.txt`);
- the measured facts behind the instruction's bounds (`facts.txt`) and the outage facts (`outage_facts.txt`);
- the two correct alternatives (`mmpp_comparator.py`, `full_imputation_variant.py`);
- every control's verifier result (`control_results.json`);
- the final-version validation (`final_validation.txt`), the raw records of the five verifier runs
  (`determinism/`) and the run records (`runs.txt`);
- the scripts that produced the controls and the facts (`scripts/`);
- the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`).
