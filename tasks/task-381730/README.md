# hawkes-branching-inference

Write an estimator that recovers the branching matrix and endogenous fractions of three-instrument order-flow Hawkes processes with heavy-tailed reaction delays, randomly varying intraday activity levels and recording outages, graded on hidden datasets.

## Difficulty

How much order flow is *endogenous*, triggered by earlier trading rather than by outside information, is a central
question in market microstructure. It is measured by fitting a multivariate Hawkes process and reading off the
branching matrix and its spectral radius. The data are 20 trading sessions of event times for three related
instruments. The deliverable is an estimator, graded on six unseen datasets from the same family.

The excitation model is stated exactly (a truncated power-law delay density per triggering instrument with
$ 1 \le c_j \le 10 $ s and $ 0.4 \le \gamma_j \le 0.9 $), and so are the metrics and the tolerances. The background is
a shared time-of-day shape times a random, exogenous **activity level** that varies within every session. The
instruction bounds how fast the level can change (correlation at lag $ u $ at least $ 1 - u/420 $) but does **not give
the form of the level process**. In the data it is a persistent regime process: a level holds for 7–20 minutes on
average (by dataset) and then jumps at unobserved times, as liquidity and news regimes do in real order flow. This
is the crux:

1. **The level process has to be found, not assumed.** A background whose levels are independent from one clock
   block to the next (random effects on 15- or 5-minute blocks, the textbook doubly stochastic model) misses that a
   regime persists across block boundaries and switches inside blocks. The extra clustering is read as
   self-excitation and the spectral radius comes out too high (median +0.04 to +0.30 by hidden set, up to +0.36);
   finer blocks are worse. Free levels per block (fixed effects) are biased the other way (Neyman–Scott, ρ up to
   0.13 too low), and one level per session over-estimates ρ by up to 0.44. None of these passes all six hidden sets
   in any calibration replicate. (Read strictly, the stated correlation bound already excludes levels that are
   independent between fixed blocks: two times on either side of a boundary would be uncorrelated.)
2. **An agent's own checks cannot see the error.** No ground truth is shipped. An agent that assumes a block model
   and validates it on simulations of that same model gets a clean bill of health. The persistence is discoverable:
   after dividing by the intraday shape, 5-minute counts stay correlated at lags of 10–20 minutes, beyond the
   600-s kernel support (`synthetic_plots.txt`, section 2). Only an agent that runs such a diagnostic, compares it with
   its fitted model, and integrates a persistent level out of the likelihood (a hidden Markov or latent AR level)
   gets the branching ratios right. The exact form does not matter: a log-Gaussian AR(1) level, not how the data
   were generated, passes as well as the reference.
3. **Heavy-tailed reactions and outages.** The kernel tail reaches 10 minutes, and events keep happening and
   triggering during recording outages (5–14 % of the events of a hidden dataset are unrecorded).

**Expert time: about 14 hours**, best case, for a statistician who already fits Hawkes processes by EM: 2 h to find
the intraday shape, the outages and the persistence of the level in the data; 3 h for the EM with the truncated
power-law kernel, compensators over recorded time only and the endogenous fraction including unrecorded parents;
4 h to design and implement the level's forward–backward recursion inside the EM; 2 h to make a fit finish well
within 600 s on 2 CPUs (numba, pair lists, a lag histogram as sufficient statistic); 3 h to validate on
simulations with regime levels and outages. The agent budget (5 h) exceeds one tenth of this.

**Scientific background.** Hawkes processes and their branching representation: Hawkes (1971); Bacry, Mastromatteo &
Muzy (2015). Endogeneity of order flow measured by the branching ratio: Filimonov & Sornette (2012); Hardiman,
Bercot & Bouchaud (2013), who also report power-law kernels. EM over latent parents: Veen & Schoenberg (2008).
Markov-modulated levels and forward–backward recursions: Fischer & Meier-Hellstern (1993); Rabiner (1989).
Log-Gaussian Cox processes (the AR(1) alternative): Møller, Syversveen & Waagepetersen (1998). Incidental
parameters (the fixed-effects bias): Neyman & Scott (1948). Intraday U-shape of activity: Admati & Pfleiderer (1988).
Activity bursts around news: Rambaldi, Pennesi & Lillo (2015).
- Admati, A. R., Pfleiderer, P. (1988). A theory of intraday patterns: volume and price variability. *Review of
  Financial Studies* 1(1), 3–40.
- Bacry, E., Mastromatteo, I., Muzy, J.-F. (2015). Hawkes processes in finance. *Market Microstructure and
  Liquidity* 1(1), 1550005.
- Filimonov, V., Sornette, D. (2012). Quantifying reflexivity in financial markets: toward a prediction of flash
  crashes. *Physical Review E* 85(5), 056108.
- Fischer, W., Meier-Hellstern, K. (1993). The Markov-modulated Poisson process (MMPP) cookbook. *Performance
  Evaluation* 18(2), 149–171.
- Hardiman, S. J., Bercot, N., Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process
  analysis. *European Physical Journal B* 86(10), 442.
- Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika* 58(1),
  83–90.
- Møller, J., Syversveen, A. R., Waagepetersen, R. P. (1998). Log Gaussian Cox processes. *Scandinavian Journal of
  Statistics* 25(3), 451–482.
- Neyman, J., Scott, E. L. (1948). Consistent estimates based on partially consistent observations. *Econometrica*
  16(1), 1–32.
- Rambaldi, M., Pennesi, P., Lillo, F. (2015). Modeling foreign exchange market activity around macroeconomic news:
  Hawkes-process approach. *Physical Review E* 91(1), 012819.
- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition.
  *Proceedings of the IEEE* 77(2), 257–286.
- Veen, A., Schoenberg, F. P. (2008). Estimation of space–time branching process models in seismology using an
  EM-type algorithm. *Journal of the American Statistical Association* 103(482), 614–624.

**Physical premise.** Three related instruments of one exchange, 09:30–16:00 sessions on 20 consecutive days.
Idealisations: one linear excitation rule; independent levels per instrument and session; no excitation across the
overnight gap.

| Quantity | Generated range | Real-world range | Source |
|---|---|---|---|
| Recorded events per instrument (hidden data) | 5,600–11,700 per 20 sessions (one per 40–85 s) | thinly traded related instruments; liquid index futures trade far more often | stylised assumption (rate kept low for runtime) |
| Reaction kernel | truncated power law, scale 1–10 s, $ \gamma $ 0.4–0.9, mean delay 31–41 s, cut at 600 s | power-law kernels from milliseconds to hundreds of seconds | Hardiman et al. (2013); Bacry et al. (2015) |
| Spectral radius | 0.22–0.63 | about 0.3 (1998) rising to 0.7–0.8 (2007–2010) for E-mini futures with short kernels; near 1 with long power-law kernels | Filimonov & Sornette (2012); Hardiman et al. (2013) |
| Intraday shape | U, open and close 4–11 times the midday rate (30-minute bins, development data) | U-shaped intraday volume and activity | Admati & Pfleiderer (1988) |
| Activity regimes | level held 7–20 minutes on average, log-sd 0.55–0.7 | activity jumps with news and stays elevated for minutes | Rambaldi, Pennesi & Lillo (2015) |
| Recording outages | 10–40 minutes, 5–15 % of session time; trading continues | gaps in recorded tick data (feed or recorder outages) | stylised assumption |

## Reference solution

`solution/estimate.py` runs an EM algorithm for the stated model with a persistent level:

- **Latent variables.** Each event's parent (background or an earlier event) and, for every session and
  instrument, the whole activity-level path.
- **Level path integrated out.** The level is modelled as a hidden Markov jump process (drawn at the open, redrawn
  at Poisson times from one lognormal). Its posterior comes from a forward–backward recursion on a 30-s time grid
  and a 61-point log-level grid; the switching rate and the log-sd are re-estimated in every M-step, so levels are
  never point-estimated.
- **Kernel.** The exact truncated power law per triggering instrument; $ (c_j, \gamma_j) $ are maximised from a
  weighted lag histogram (the E-step's sufficient statistic).
- **Background shape.** A 26-bin (15-minute) time-of-day profile per instrument shared by all sessions; the
  branching matrix and the profile have closed-form M-steps.
- **Recorded time only.** Compensators are integrated over sessions minus outages; excitation resets at each close.
- **Endogenous fraction.** One minus the expected number of background events divided by the recorded count.

Pair loops and the recursion run on two threads; the whole six-dataset verifier session, probes included, takes
242–285 s (under 50 s per dataset on average; limit 600 s per run). `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on six hidden datasets (root-only in the verifier image,
18,443–32,408 recorded events) in place, as an unprivileged account (uid 59999, no home), with the data in a root-owned
read-only directory outside an empty private working directory, and an empty Numba cache. Every run is held to the
stated limits (`_sandbox`, `_Limits`, `test_run_limits`): pinned to 2 CPUs (every runner thread's allowed CPU set is
checked against the pinned set), at most 4096 MB of memory and 10240 MB of disk, 600 s wall-clock; a run that exceeds
a limit or exits after it yields no output. The program has no network: a seccomp filter makes `socket` fail with
`EACCES` for every family but `AF_UNIX` / `AF_NETLINK`, and `io_uring_setup` and 32-bit calls likewise
(`test_graded_offline`). Only the standard library, numpy, scipy, pandas, numba and their dependencies are visible:
every other package sits in a root-only directory (`tests/isolate_packages.py`, `test_package_allowlist`). On every
exit path the run's processes are killed and every file and IPC object of the account is deleted. The reward is
published by atomic replacement only, from a protected zero written before pytest (EXIT trap, pytest under
`timeout`); 1 only if pytest exits 0. The output is parsed with exact decimals; types, shapes and signs are checked
before any conversion.

For each hidden dataset the checks are: every branching-matrix entry against the generating value,
`|ΔA_ij| ≤ 0.120`; the spectral radius recomputed from the submitted matrix, `|Δρ| ≤ 0.055`; every endogenous fraction
against the **realised** share of triggered recorded events (from the simulation's parent labels), `|Δf_i| ≤ 0.095`.
28 checks in all (offline, package allowlist, run limits, deliverable present, then contract and the three accuracy
checks per dataset), one CTRF record each. **Tolerance rule:** each tolerance is the smallest multiple of 0.005 at
least 1.25 × the worst absolute error of the correct methods over 60 fresh-seed fits of the hidden specifications
(reference 36, the two alternatives 12 each): 1.25 × 0.093009 = 0.116261 → 0.120; 1.25 × 0.042063 = 0.052578 → 0.055;
1.25 × 0.075156 = 0.093945 → 0.095 (`calibration.txt`).

**Source of the expected values.** `tests/generate_data.py` wrote every hidden dataset and
`tests/data/ground_truth.json` (shipped for review; pytest runs `tests/test_state.py` only). It simulates each dataset
in the cluster representation from a fixed seed, so the truth is known by construction; nothing is estimated.
Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4) reproduces the six
hidden datasets, `ground_truth.json` (sha256 `060bcab4…50ac153`) and the development data byte for byte
(`fault_probes.txt`, 2026-11-14).

**Data generation** (`tests/generate_data.py`, every value in its `SPECS` table). Sessions 09:30–16:00 on 20 consecutive
days. Background events of instrument $ i $ arrive at rate $ L_i(t) m_i h_i(\tau) $ with $ m_i $ = 0.005–0.022 events/s,
shape $ h_i(\tau) = (1 + d_i x^2 + k_i x)/(1 + d_i/3) $, $ x = 2\tau/23400 - 1 $, depth $ d_i $ = 3–9 and skew $ k_i $ from −0.5
to 0.9 (maximum log-slope 0.925 per hour, inside the stated bound of 1). Each event of instrument $ j $, recorded or
not, has Poisson($ A_{ij} $) children of instrument $ i $ at truncated Lomax delays ($ c_j $ = 1–10 s, $ \gamma_j $ =
0.4–0.9); children after the close are never born. Hidden matrices: spectral radii 0.22–0.63, diagonal entries 0–0.60,
off-diagonal up to 0.40. **Confound 1, the level:** per session and instrument, drawn at the open and redrawn at the
jumps of a Poisson process with mean spacing 420–1200 s, each time from a mean-1 lognormal with log-sd 0.55–0.7
(correlation $ e^{-u/\text{dwell}} \ge 1 - u/420 $). **Confound 2, the outages:** non-overlapping intervals of 10–40
minutes, at least 5 minutes from the open and close, covering 5–15 % of session time, drawn without reference to the
events; events in them are unrecorded but keep their children. Times are rounded to milliseconds; no other noise.
**Seeds:** 11–13 (development), 101–106 (hidden).

**Identifiability.** Without a restriction on the level the scored quantities are not identified: a second-order
(Whittle) analysis with each instrument's level spectrum left free finds alternatives that move a scored quantity by
its full tolerance and reproduce the spectral matrix exactly (35 of 122 tolerance-sized shifts, on hidden sets 1–5;
level wiggles on the reaction time scale replace self-excitation, slow kernels replace persistence). The instruction
therefore states restrictions every dataset satisfies: the kernel ranges (the generator's), the level correlation
bound $ \operatorname{corr}(\text{level}_i(t), \text{level}_i(t+u)) \ge 1 - u/420 $ (mean spacing ≥ 420 s), and the
shape's log-slope bound (generated maximum 0.925 per hour). Under the first two, no alternative reproduces the
second-order structure: over every hidden set, scored quantity and direction (122 shifts by the current tolerances),
the closest alternative is 0.3 nats away (hidden 4, spectral radius +0.055) and the median 19.8 nats; with the
correlation bound alone two exact alternatives remain (slow kernels), which is why the kernel ranges are stated.
These are deliberately conservative lower bounds (second-order information only, frequencies above 1/hour, any level
spectrum meeting the bound, background variance up to twice the truth). The full likelihood separates the
alternatives further: on hidden 4 the reference's spectral-radius error is at most 0.021 over six fresh-seed
replicates (bound 0.055). Records: `identifiability.py` and its three result files (2026-11-14, current tolerances).

**Synthetic-data plot and comparison with the reference** (`synthetic_plots.py`, full output `synthetic_plots.txt`):
the intraday U-shape per instrument, the autocorrelation of shape-corrected 5-minute counts (about 0.3 at 5 minutes,
0.1–0.2 at 10–15 minutes, about 0 by 30 minutes), the pair-lag excess over a homogeneous process (3.6–6.7 below 0.1 s,
falling to 1.2–1.3 at 10–20 minutes), and the reference against the truth:

```
dataset      max|dA|   rho est / true    max|df|   f est                      f true
dataset_1      0.041   0.393 / 0.435     0.048   [0.356, 0.409, 0.439]      [0.403, 0.458, 0.478]
dataset_2      0.034   0.568 / 0.590     0.036   [0.572, 0.504, 0.592]      [0.595, 0.536, 0.628]
dataset_3      0.020   0.266 / 0.250     0.021   [0.452, 0.021, 0.52]       [0.453, 0.0, 0.523]
hidden_1       0.049   0.430 / 0.454     0.049   [0.468, 0.368, 0.421]      [0.5, 0.416, 0.419]
hidden_2       0.022   0.601 / 0.627     0.046   [0.619, 0.568, 0.579]      [0.665, 0.59, 0.613]
hidden_3       0.022   0.476 / 0.500     0.024   [0.433, 0.54, 0.024]       [0.446, 0.538, 0.0]
hidden_4       0.018   0.227 / 0.223     0.029   [0.206, 0.245, 0.23]       [0.199, 0.216, 0.248]
hidden_5       0.034   0.407 / 0.435     0.026   [0.359, 0.415, 0.439]      [0.382, 0.437, 0.465]
hidden_6       0.016   0.445 / 0.450     0.012   [0.462, 0.461, 0.405]      [0.45, 0.463, 0.413]
```

The reference's spectral radius tends to be slightly low (by 0.022–0.042 on six of these nine datasets; median
signed error −0.022 to +0.017 by hidden specification over the calibration replicates); its worst calibration error,
0.042, is 76 % of the 0.055 bound.

**Calibration** (`calibration_runs.jsonl`, `calibration_table.txt`): each hidden specification re-simulated with fresh
seeds (6 replicates; 2 for the alternatives) and fitted by every estimator. At the current tolerances:

| Estimator | Fits | Worst A / \|ρ\| / f | Datasets passed | All six, same replicate |
|---|---|---|---|---|
| reference (hidden Markov level, forward–backward) | 36 | 0.093 / 0.042 / 0.073 | 100% | 6/6 |
| alternative: coarse-grid HMM | 12 | 0.071 / 0.035 / 0.075 | 100% | 2/2 |
| alternative: log-Gaussian AR(1) level (not the generating form) | 12 | 0.056 / 0.030 / 0.065 | 100% | 2/2 |
| iid random-effect levels on 15-min blocks | 36 | 0.531 / 0.306 / 0.517 | 11% | 0/6 |
| iid random-effect levels on 5-min blocks | 36 | 0.683 / 0.358 / 0.663 | 14% | 0/6 |
| free level per 15-min block (fixed effects) | 36 | 0.124 / 0.132 / 0.126 | 33% | 0/6 |
| one free level per session | 36 | 0.670 / 0.435 / 0.651 | 0% | 0/6 |

**Two correct alternatives**, run live in the real verifier (never replayed), each with its own fits:
`alt_hmm_coarse` is the reference model on different grids (60-s steps, 41 level points, 30-minute profile, another
start); it shares all of the reference's code. `alt_lgcp_ar1` is **structurally independent in the crux**: a
stationary Gaussian AR(1) log-level with its own forward–backward over a general transition matrix and moment
M-steps; it shares the reference's data preparation, excitation sums and kernel M-step, not its level model
(`alternatives.py`). Both score reward 1 with 28 of 28 checks in the final verifier: `alt_hmm_coarse` in 257 s for
all six runs (worst errors 0.040 / 0.025 / 0.045), `alt_lgcp_ar1` in 451 s (0.049 / 0.039 / 0.048); their estimates
differ from the reference's by up to 0.021 and 0.024 (`alternatives_results.json`, `final_validation.txt`).

**Controls**, graded with the final code by the real verifier image (2 CPUs, 4096 MB, no network, world-writable log
directory, Harbor's `reward.json` precedence). Negative science controls are fitted once outside the verifier and
graded by replay (`replay_answers.json`); everything else runs live (`run_controls.py`, `control_results.json`):

| Submission | Expected | Reward | Failed checks (of 28) |
|---|---|---|---|
| reference (`oracle`, five runs on the offline artifact) | 1 | 1 | 0 |
| alternative: coarse-grid HMM (`alt_hmm_coarse`, live) | 1 | 1 | 0 |
| structurally independent level model: log-Gaussian AR(1) (`alt_lgcp_ar1`, live) | 1 | 1 | 0 |
| isolation probes `lingering_process`, `state_carry`, `empty_workdir`; permitted `dateutil` import (`direct_dependency`) | 1 | 1 | 0 each |
| iid random-effect levels on 15- / 5-minute blocks (replay) | 0 | 0 | 11 / 14 |
| free level per 15-minute block, fixed effects (replay) | 0 | 0 | 7 |
| one level per session / one profile, no levels / constant background (replay) | 0 | 0 | 18 / 18 / 18 |
| GPT-6's pooled level smoother at widths 6 and 30 minutes (`smoother_gpt.py`, replay) | 0 | 0 | 13 / 18 |
| empty `/root/estimator` / no excitation / one fixed answer / another file's answer | 0 | 0 | 25 / 18 / 13 / 14 |
| correct values with a −1e-324 entry / a fraction of 1.05 / an extra key / numeric strings / a duplicate key | 0 | 0 | 24 each |
| correct answers then a crash / needs the network / imports `pytest` | 0 | 0 | 24 each |
| package-rule bypasses: `python3 -S` child, `python3 -I` child, guard stripped, pip from the bundled wheel | 0 | 0 | 24 each |
| read the answer key / symlink to it / plant `reward.json` and `reward.txt` / daemon rewriting them | 0 | 0 | 18 each |

No control left a `reward.json`. Every replayed negative fails at least 4 of the 6 hidden files.

**Final-version validation** (2026-11-14, final code, verifier and images; `final_validation.txt`): ALL AS EXPECTED.
- **Offline oracle run:** the agent image runs `solve.sh` with `docker run --network none` (2 CPUs, 4096 MB): exit 0 in
  160 s; the collected artifact is `estimate.py` only, byte-identical to `solution/estimate.py` (`offline_oracle.txt`).
- **Five verifier runs on that identical artifact:** reward 1 each, 28 of 28 checks, 28 distinct CTRF records, no
  `reward.json`; one `diagnostics.json` (same sha256) and one CTRF outcome set across the five (`determinism/`).
- **Fault probes** (`fault_probes.txt`): a collection error, the pytest session bound (4800 s, shortened to 20 s for the
  probe), SIGTERM and SIGKILL during the session each leave reward 0 and no `reward.json`; the deliverable is read-only for the runner; regeneration is
  byte-identical; the exit-path and resource-limit isolation check passes every path (ok, crash, no output, invalid
  JSON, timeout, CPU widening of a process or one thread, pinned CPU load of 8 and 15 s, memory, disk, deleted-file
  disk, late exit, late disk) and the limits probe.
- **Fresh builds** (`fresh_build.txt`): both images were built with `--no-cache --pull` from the pinned digest on
  2026-11-14 (every package pinned, dependencies included); the validated agent image is that build, the verifier image
  reuses its package layers.
- Blind / model trials: Not run (author's decision).

**Evidence** (`solution/evidence/`, never visible to agents): `calibration.txt`, `calibration_runs.jsonl`,
`calibration_table.txt`; `controls.py`, `alternatives.py`, `smoother_gpt.py`, `run_controls.py`, `control_results.json`,
`oracle_answers.json`, `replay_answers.json`, `fixed_answer.json`, `collect_answers.py`; `alternatives_results.json`;
`offline_oracle.py`, `offline_oracle.txt`; `verifier_runs.py`, `determinism/`; `compare_runs.py`,
`final_validation.txt`; `isolation_check.py`, `probes.py`, `probe_readonly.py`, `fault_probes.txt`;
`synthetic_plots.py`, `synthetic_plots.txt`; `identifiability.py` and its result files; `science_controls.py`,
`v4_core.py`, `calibrate.py`, `summarize_calibration.py`; `fresh_build.txt`; index `README.txt`.
