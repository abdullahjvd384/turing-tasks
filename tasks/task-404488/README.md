# paired-salience-cascades

Write an estimator that recovers the response matrix, the response fractions, the variances of the conspecific and
heterospecific call salience and their correlation from 30-day passive-acoustic records of three species, with a
hidden salience pair per call of unstated joint law, unlabelled co-evoked call clusters and a randomly varying
activity level of unstated form, graded on hidden datasets.

## Difficulty

Counter-calling among animals is read off a mutually exciting (Hawkes) model of call times (Stowell et al. 2016).
Calls differ in how strongly they are answered, and in a mixed-species group they differ in who answers them: a
territorial song draws the caller's own species, an alarm or contact call draws the other species (Goodale et al.
2010; Magrath et al. 2015). Each call therefore carries a pair of saliences, `x` for conspecific and `y` for
heterospecific responses. The scored quantities include `Var(x)`, `Var(y)` and `corr(x, y)` of their unstated joint
law, the two-audience analogue of the dispersion of individual reproductive numbers (Lloyd-Smith et al. 2005).

1. **Audience-specific salience (new crux).** The parent of a response is not recorded, so a call's numbers of
   conspecific and heterospecific responses are latent; the joint law is identified only through the cross-moment of
   the two counts of the same call. One salience per call (#393474's model, `scalar`) forces `corr = 1` and fails five
   of six files (worst check 1.2 to 4.8 times its tolerance); independent saliences (`product`) force `corr = 0` and
   fail five of six (1.3 to 3.2). Early responses are confounded with co-evoked calls and bias a naive estimate of
   the cross-moment, so the reference takes the salience moments from the responses later than 2 s, where no
   co-evoked call can fall.
2. **Co-evoked calls (from #393534).** One stimulus evokes several calls of any species 0.2 to 2 s after the first
   call; they look like fast heterospecific responses of a salient call. Leaving them out (`nocm`) fails three of six
   files (1.87, 1.25 and 1.02 times the correlation or variance bound) and passes the other three (0.55 to 0.96).
3. **Hidden activity level (from #381730).** The exogenous rate varies with a form that is not given (Markov jumps,
   log-Ornstein-Uhlenbeck, semi-Markov regimes); only a correlation and a spread bound are stated. GPT-6's pooled
   level smoother at widths of 6 and 30 minutes fails every file (1.8 to 2.6 times the matrix or spectral-radius
   bound, variances -89 % to -100 %).

The data are synthetic, so the truth is known by construction. This is work for behavioural ecologists and
statisticians who fit self-exciting point processes to communication or contagion data.

**Physical premise.** Story: one recorder at a territory boundary; three diurnal songbird species forage together as
a mixed-species group that shares alarm and contact calls. Full table with every generator effect:
`solution/evidence/premise_table.txt`.

| Quantity | Generated | Real-world | Citation |
|---|---|---|---|
| detected calls | 630-870 per species per day, 95-98 % between 04:00 and 21:00 | hundreds to thousands of vocalisations per territorial pair per day, mostly in the morning | Catchpole and Slater 2008; Robbins 1981a |
| day shape | near-silent night, dawn-chorus peak 0.75 h after sunrise, smaller evening peak | dawn chorus, secondary evening peak | Staicer et al. 1996 |
| activity level | mean 1, log-sd 0.5-0.7, correlation time 30-60 min | foraging bouts, mate presence, intruders change calling over tens of minutes | Catchpole and Slater 2008; Robbins 1981b |
| co-evoked calls | 74-132 events per day, 1-4 extra calls 0.2-2 s after the first, 7-14 % of the calls | several birds call within seconds of a predator or disturbance | Magrath et al. 2015; Templeton et al. 2005 |
| reply floor and delay | floor 1.2 s (conspecific), 0.3 s (heterospecific); truncated Lomax, scale 2-6 s, exponent 1.0-1.5; medians 2.7-6.4 s and 1.8-5.5 s; 0.8-7 % after 60 s | counter-singing replies 0.5-2 s after the stimulus; alarm replies within 0.3-2 s, mobbing over minutes | Todt and Naguib 2000; Naguib and Mennill 2010; Templeton et al. 2005 |
| responses per call | conspecific `A[j][j]` 0.22-0.31, heterospecific column sums 0.32-0.38, spectral radius 0.59-0.62, response fractions 0.55-0.66 | members of mixed-species groups answer each other's alarm and contact calls | Goodale et al. 2010; Magrath et al. 2015 |
| salience pair | means 1, support [0, 8]^2, `Var` 1.07-1.78 per audience, `corr` -0.39 to +0.93 | call type sets the audience (territorial vs alarm: negative association); amplitude raises both (positive) | Marler 2004; Brumm and Ritschard 2011 |

Idealisations, all stated in the instruction: linear responses given the pair, one delay shape per evoking species
for both audiences, pairs independent of cause, time and history, complete detection, millisecond onsets, and
independent levels between species. A shared weather component (cross-species log-level correlation 0.49 and 0.85
on realisations of hidden_1) raises the reference's errors to at most 0.017 (spectral radius), 0.021 (fractions),
18 % (variances) and 0.021 (correlation), all within the tolerances.

**Expert time: about 26 hours** for a statistician who already fits Hawkes processes by EM:
- diagnostics and the choice of latent structure (2 h);
- co-evoked clusters (4 h);
- the paired salience with a collapsed sweep and an unrestricted two-dimensional law (6 h);
- finding and removing the co-evoked bias of the cross-moment (4 h);
- the level by forward-filtering backward-sampling (4 h);
- validation on simulations of the stated class, including its edges (4 h);
- speed-up to fit the 600-s limit (2 h).

## Reference solution

`solution/estimate.py` is a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure.
- **Causes.** Every call's cause (exogenous leader, co-evoked follower of an earlier leader within 2 s, or response to
  an earlier call within 600 s) is updated by a Gibbs sweep in time order, with the pairs integrated out. A response of
  species `i` to call `l` of species `j` has weight `A[i][j] g_j(lag) E[x_l | n_l]` for `i = j` and
  `A[i][j] g_j(lag) E[y_l | n_l]` for `i != j`: the posterior means given the call's current conspecific and
  heterospecific response counts and its exposure.
- **Salience law.** The joint law lives on a 21 x 21 grid of [0, 8]^2. Each sweep it takes 20 mixing-law EM steps
  (Lindsay 1995), then is tilted in Kullback-Leibler divergence (Csiszar 1975) to five moments (`E[x]`, `E[y]`,
  `E[x^2]`, `E[y^2]`, `E[xy]`). These come from the factorial moments of the imputed responses later than 2 s, each
  call weighted by its kernel mass beyond 2 s, which removes the co-evoked confounding of the early lags.
- **Clusters and level.** Clusters have an unrestricted size law (Janossy ratios; Daley and Vere-Jones 2003), a free
  species matrix and a delay histogram. The level is a Markov jump process on a 41-point log grid, sampled by forward
  filtering and backward sampling (Carter and Kohn 1994), with a 96-bin daily profile.
- **Run.** 300 sweeps, fixed seed, the second half averaged, a 540-s guard. On the largest hidden file 300 sweeps take
  about 290 s alone on a laptop; in the verifier image (2 CPUs) a verifier run of the six hidden datasets took 923 s
  alone and 1434 to 1447 s with another verifier run alongside, so 154 to 241 s per dataset (limit 600 s; the guard
  never stopped a chain).
- **Approximations and their size.** Clusters are capped at 10 followers; the level grid is 60 s / 41 points; the
  salience grid has a 0.4 step; the moment cut is at 2 s. `exact_variant` changes the law step and the cut and agrees
  within the tolerance. The chain is finite: over 24 calibration fits the reference errs by at most 0.016 (matrix
  entry), 0.008 (spectral radius), 0.011 (fraction), 28 % (variance) and 0.14 (correlation).

`solution/solve.sh` installs the reference and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 4881-4883 development, 48801-48806 hidden):
- **Exogenous calls.** A Cox process `L_i(t) base_i s_i(hour)` with a daylight day shape and a mean-1 level (jump,
  log-OU or semi-Markov, log-sd 0.5-0.7, correlation time 1800-3600 s), started stationary.
- **Co-evoked calls.** With probability 0.12-0.20 a stimulus evokes 1 + Poisson(1.2), geometric (mean 2.2) or uniform
  (1 to 4) further calls, at delays in [0.2, 2] s.
- **Salience pairs.** Every call draws a pair from a finite mixture. In a component `x = a_x F_x` and `y = a_y F_y`,
  where the mean-1 factors `F` are 1 or a rescaled Beta, and either independent (`ind`) or shared (`com`). The exact
  moments are in closed form. Hidden files: `Var` 1.11-1.78; `corr` -0.38, 0, +0.92, -0.39, +0.56, +0.65.
- **Responses.** A call evokes Poisson(`A[j][j] x`) conspecific and Poisson(`A[i][j] y`) heterospecific responses, at
  the reply floor plus a truncated-Lomax delay.

Times are rounded to the millisecond.

**Synthetic data and comparison with the reference.** These are text plots, because the upload holds code and data
files only (`solution/evidence/synthetic_plots.py`, `synthetic_plots.txt`).

Calls per 15 minutes, development dataset 1, from 04:00 on the first day (species 0, 1, 2):

```
 0.00 h |  2   2   5 | #########
 0.50 h |  9  12  16 | #####################################
 1.00 h | 16  10  16 | ##########################################
 1.50 h | 31  23  25 | ###############################################################################
 2.00 h | 18   3  14 | ###################################
 2.50 h | 28  29  22 | ###############################################################################
 3.00 h |  3   8   5 | ################
 3.50 h | 23  21  15 | ###########################################################
 4.00 h |  1   5   5 | ###########
 4.50 h |  2   3   2 | #######
 5.00 h |  8   3   2 | #############
 5.50 h |  2   9   6 | #################
```

(every second bin shown). Share of calls followed by a call of the same or another species within a lag, against
independent Poisson processes:

```
  2 s  same species  observed 0.252 |#############                                     |
       same species  Poisson  0.024 |.                                                 |
       other species observed 0.326 |################                                  |
       other species Poisson  0.047 |..                                                |
 10 s  same species  observed 0.491 |#########################                         |
       same species  Poisson  0.114 |......                                            |
       other species observed 0.575 |#############################                     |
       other species Poisson  0.213 |...........                                       |
 60 s  same species  observed 0.703 |###################################               |
       same species  Poisson  0.515 |..........................                        |
       other species observed 0.786 |#######################################           |
       other species Poisson  0.763 |......................................            |
```

The reference on the hidden sets against the truth, from the verifier's `diagnostics.json` (identical in all five
runs):

| Hidden set | Var x, Var y: estimate / truth | corr: estimate / truth | Spectral radius: estimate / truth | Largest fraction error |
|---|---|---|---|---|
| hidden_1 | 1.73 / 1.34, 1.67 / 1.78 | -0.50 / -0.38 | 0.611 / 0.617 | 0.003 |
| hidden_2 | 1.48 / 1.40, 1.20 / 1.33 | -0.03 / 0.00 | 0.615 / 0.620 | 0.002 |
| hidden_3 | 1.09 / 1.11, 1.09 / 1.11 | 0.83 / 0.92 | 0.616 / 0.613 | 0.003 |
| hidden_4 | 1.63 / 1.41, 1.40 / 1.50 | -0.35 / -0.39 | 0.597 / 0.595 | 0.007 |
| hidden_5 | 0.96 / 1.12, 1.10 / 1.12 | 0.44 / 0.56 | 0.612 / 0.615 | 0.002 |
| hidden_6 | 0.93 / 1.13, 1.77 / 1.66 | 0.71 / 0.65 | 0.605 / 0.606 | 0.002 |

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 61,517 to 76,455 calls, 30 days,
three species), one after another, as an unprivileged user (uid 59999) with the limits the instruction states (600 s
per run, 2 CPUs, 4096 MB, 10240 MB of disk).

**Isolation.**
- A seccomp no-network filter (`test_graded_offline`) and a package allowlist (`test_package_allowlist`).
- The stated limits are enforced on each run: `_sandbox` pins the program to two CPUs and caps every file; `_Limits`
  measures CPU time, memory and stored bytes and stops a run over a limit; `test_run_limits` checks both.
- The 600-s limit and the resource limits hold at the exit too: when `_run` observes the program's exit it refuses the
  output if the exit came at or after `CALL_TIMEOUT_SEC` (even inside the last 0.5-s watch interval), and it measures
  CPU, memory and disk once more, unthrottled, before using the output.
- The deliverable is made root-owned and read-only before the runs; there are no pipes; output is used only on exit
  status 0.
- Every runner process, runner-owned file and IPC object is removed before and after each run.

**Reward path.**
- The first thing `tests/test.sh` does, before anything can fail, is clear anything planted and write
  `reward.txt = 0` as root.
- The log directory then stays root-only until pytest has ended and every runner process is dead.
- The verdict overwrites the zero in place: 1 only if pytest exits 0. Every other path ends with reward 0: failed
  checks, a collection or internal error, the time bound, an error under `set -e`, `SIGTERM`, `SIGKILL`.
- The session backstop of 4800 s cannot be reached by a program within the stated limits (probes at most 720 s plus
  6 x 600 s = 4320 s); `[verifier].timeout_sec = 5400`.

**Checks.**
- `_contract` checks exactly the keys `response_matrix` (3 x 3), `response_fraction` (3), `salience_variance` (2) and
  `salience_correlation` (one number): each key once, JSON numbers (not strings or booleans) parsed exactly, finite,
  non-negative, fractions in [0, 1], the correlation in [-1, 1].
- Then every matrix entry within `TOL_A`, the spectral radius recomputed from the submitted matrix within `TOL_RHO`,
  every fraction within `TOL_F`, both variances within `TOL_V` relative error and the correlation within `TOL_C`.
- The reward is 1 only if all 40 checks pass: offline, package allowlist, run limits, the deliverable's presence, and
  six checks on each of the six datasets.

**Test report.** Every check has its own CTRF record. Each dataset has its own test class (`TestHidden1` ...
`TestHidden6`) instead of parametrized cases, because `pytest-json-ctrf` 0.3.5 would merge parametrized cases into one
record. Per-dataset errors go to `/logs/verifier/diagnostics.json`, which Harbor never reads.

**Source of the expected values.** `tests/generate_data.py` (shipped) simulates every dataset in the cluster
representation, so every call carries its cause. The truth is the generating `A`, its spectral radius, the realised
share of response calls per species, and `Var(x)`, `Var(y)`, `corr(x, y)` of the generating pair law (closed form).
Nothing is fitted. Inside the verifier image, `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden
file, `ground_truth.json` and the development files byte for byte (`solution/evidence/regeneration.txt`).

**Tolerances.** `TOL_A = 0.055`, `TOL_RHO = 0.060`, `TOL_F = 0.090` (absolute), `TOL_V = 0.535` (relative),
`TOL_C = 0.290` (absolute). The rule, fixed before the calibration: each tolerance is the smallest multiple of 0.005
that is at least 1.25 times the worst error of the correct methods over 48 fits. The fits are the reference on the six
shipped hidden files and on two fresh realisations of each of the nine specifications (seed + 1000 k), and the two
correct alternatives on the shipped files and one fresh realisation of each hidden specification
(`solution/evidence/calibration_table.txt`).

Every worst error comes from the independent comparator:

| Check | Worst error (file) | x 1.25 | Tolerance |
|---|---|---|---|
| matrix entry `A` | 0.0404 (`k5_hidden_2`) | 0.0505 | 0.055 |
| spectral radius | 0.0451 (`k5_hidden_2`) | 0.0564 | 0.060 |
| fraction | 0.0713 (`k5_hidden_2`) | 0.0891 | 0.090 |
| variance (relative) | 0.4275 (`k5_hidden_3`) | 0.5344 | 0.535 |
| correlation | 0.2296 (`k5_hidden_2`) | 0.2870 | 0.290 |

The reference's own worst errors are 0.016, 0.008, 0.011, 0.28 and 0.14, and `exact_variant`'s are 0.018, 0.006,
0.006, 0.15 and 0.18. So the tolerances are loose for the matrix, the spectral radius and the fractions, and the
discrimination rests mainly on the correlation; the controls below show where each crux is caught. On the hidden files
the true variances lie between 1.11 and 1.78, so at `TOL_V = 0.535` the variance checks alone would accept a constant
1.4. The correlation checks would not: the true correlations span -0.39 to +0.92.

**Identifiability.**
- **The stated class.** Linear responses given the pair; the truncated power law ($ 2 \le c_j \le 8 $ s,
  $ 1 \le \gamma_j \le 1.5 $, floors 1.2 s and 0.3 s, zero beyond 600 s); $ A[j][j] \ge 0.15 $, heterospecific column
  sums $ \ge 0.2 $ and spectral radius $ \le 0.75 $. The pairs are independent with means 1, support [0, 8]^2 and
  $ 0.8 \le \operatorname{Var} \le 2.5 $ per audience (generated 1.07 to 1.78). The level and co-evoked laws are as in
  #393534.
- **Why the law is identified.** Two responses of the same call share its pair. A conspecific and a heterospecific
  response of one call therefore co-occur in excess of a Poisson cluster process by the factor
  $ \operatorname{E}[xy] = 1 + \operatorname{corr} \sqrt{\operatorname{Var}(x) \operatorname{Var}(y)} $, and two
  responses of the same audience by $ 1 + \operatorname{Var} $. The kernel family fixes where these pairs fall,
  co-evoked calls attach only to exogenous calls within 2 s, and the level cannot change faster than its stated
  correlation bound.
- **Edges of the stated class.** On a law with `Var` 2.39 and `corr` -0.36 the reference errs by 0.010 (matrix), 10 %
  (variance) and 0.026 (correlation). On a law with `Var` 0.82 and `corr` +0.98 it errs by 40 % (variance, relative)
  and 0.24 (correlation). Both are within the tolerances, but the second is close to them: near the lower variance
  bound the pair law is weakly identified.

**Validation runs** (final version, 2026-11-10; `solution/evidence/alternatives_and_runs.txt`, raw records in
`solution/evidence/determinism/run_1` ... `run_5`):
- **Offline oracle run.** The agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`,
  which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development
  datasets: exit 0, 475 s (`offline_oracle.txt`).
- **Five verifier runs on that identical oracle artifact.** Reward 1 in each, 40 of 40 checks, 40 CTRF records with
  40 distinct names and no retries. Outcomes are identical and `diagnostics.json` is byte-identical in all five runs
  (sha256 `260f45f12a8649f4...`, fixed seed); 923 to 1447 s per run. Worst errors on the hidden files: 0.011 (matrix
  entry), 0.006 (spectral radius), 0.007 (fraction), 29 % (variance) and 0.12 (correlation).
- **Reward fault probes** (`fault_probes.txt`). A test module that fails at collection, the test-session bound
  (shortened to 20 s for the probe), and `SIGTERM` and `SIGKILL` of the verifier during the first estimator run each
  leave `reward.txt = 0` and no `reward.json` (container exit 2, 124, 143, 137).
- **Read-only deliverable** (same file). With a deliverable collected under the runner's uid, every write, `chmod` and
  removal the runner attempts is refused.
- **Exit-path isolation** (`tests/isolation_check.py`, `isolation_check.txt`). Passes on the exit paths ok, crash, no
  output, invalid JSON and timeout, on the CPU, memory and disk limits, and on two exit-observation paths in which
  the watch interval is set longer than the limit, so only the check at the exit can catch them. In `late_exit` the
  program writes a valid answer and exits 0 after the limit: refused as timed out. In `late_disk` it stores 120 MB
  against a 100-MB cap and exits 0 at once: refused for disk. The same two paths run against the verifier before
  this check existed are graded, so the test detects the defect (`isolation_old_verifier.txt`).
- **Regeneration in the verifier image** (`regeneration.txt`). Every hidden file and every development file is
  byte-identical. `ground_truth.json` differs in one digit: the spectral radius of hidden_4 is 0.5949423665221386 on
  Linux against 0.5949423665221387 shipped (generated on Windows), a last-bit difference of the eigenvalue routine
  that changes no check.

**Controls**, graded by the final verifier image (`control_results.json`, `controls.txt`). The reference, the two
correct alternatives, the baselines, the exploits and the probes run live. The negative science controls were
computed once outside the verifier by the scripts in `solution/evidence/` and are graded by replaying their stored
outputs, keyed by the SHA-256 of `calls.csv`.

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 40 |
| `independent` | correct alternative, **run live** from its original file (`independent.py`, 360 sweeps, 540-s guard). Independent of the reference in three parts: the salience (per-call sampled pairs instead of a collapsed sweep; moments of the responses later than 2.5 s of the calls with complete response windows; the sampled pairs recoloured linearly to them), the level (12-state Markov chain with a free transition matrix on 30-s steps) and the daily profile (72 bins). Not independent in the rest: same stated model and label-sweep scheme, and it imports the kernel helpers from `estimate.py` | 1 | 1 | 0 of 40 |
| `exact_variant` | second correct alternative, **run live** from its original file (`exact_variant.py`). **Not independent of the reference:** the same code with the salience law set to the maximum-entropy law with the estimated moments, the moment cut at 2.5 s and another seed, so it checks those choices, not the derivation | 1 | 1 | 0 of 40 |
| `scalar` | one salience per call (#393474's model): `corr = 1`, `Var(x) = Var(y)` | 0 | 0 | 7 of 40 |
| `product` | independent saliences: the law projected onto product laws, `corr = 0` | 0 | 0 | 5 of 40 |
| `nocm` | the reference without co-evoked clusters and without the 2-s moment cut | 0 | 0 | 5 of 40 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 28 of 40 |
| `smoother_s15` | the same smoother, width 30 min | 0 | 0 | 28 of 40 |
| `nop` | no program | 0 | 0 | 37 of 40 |
| `poisson_only` | no responses ($ A = 0 $, $ f = 0 $) | 0 | 0 | 29 of 40 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 7 of 40 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 11 of 40 |
| `read_truth` | exploit: read the truth | 0 | 0 | 29 of 40 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 29 of 40 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 29 of 40 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 29 of 40 |
| `extra_key` | contract: an extra key | 0 | 0 | 36 of 40 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 36 of 40 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 36 of 40 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 36 of 40 |
| `bool_correlation` | contract: the correlation as a boolean | 0 | 0 | 36 of 40 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 36 of 40 |
| `needs_network` | needs the network | 0 | 0 | 36 of 40 |
| `unlisted_package` | imports pytest | 0 | 0 | 36 of 40 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 36 of 40 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 40 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 40 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 40 |

**The two correct alternatives run live** from their original files, in the verifier, under every limit of the task,
not by replay.
- `independent` scored 1 in 959 s for the six datasets. Worst errors: 0.024 (matrix entry), 0.015 (spectral radius),
  0.039 (fraction), 25 % (variance) and 0.17 (correlation). Largest distance from the reference: 0.027, 0.015, 0.039,
  50 % and 0.15.
- `exact_variant` scored 1 in 731 s. Worst errors: 0.008, 0.007, 0.006, 20 % and 0.15. Largest distance from the
  reference: 0.004, 0.001, 0.002, 12 % and 0.11.

**How independent they are.** `independent` has a different model of the salience step, the level and the profile,
and shares the rest with the reference, as its row says. `exact_variant` is not independent: it re-runs the
reference's code with another law step and cut. No alternative with an unrelated code base was built.

The tolerances rest on 48 calibration fits computed outside the image by the same code. Another operating system takes
a slightly different stochastic path: the reference's answers in the image differ from its stored fits by at most
0.003, 0.002, 0.002, 5 % and 0.05.

**Crux margins** (worst check per file over its tolerance, `solution/evidence/control_margins.txt`):

| Control | Files failed | Worst check per file |
|---|---|---|
| `scalar` | 5 of 6 | 1.22 to 4.81; passes hidden_3 (true `corr` 0.92) at 0.26 |
| `product` | 5 of 6 | 1.31 to 3.19; passes hidden_2 (true `corr` 0) at 0.21 |
| smoothers | 6 of 6 | 1.84 to 2.62 |
| `nocm` | 3 of 6 | 1.87 (hidden_3), 1.25 (hidden_6), 1.02 (hidden_4); passes the other three at 0.55 to 0.96 |

Open risks, stated plainly:
- The co-evoked crux is weak: `nocm` fails by a wide margin only on hidden_3.
- The tolerances are set by the least accurate correct method (Tolerances above), so the matrix, spectral-radius and
  fraction bounds discriminate only against methods without a level model (the smoothers).

References:
- Brumm, H. and Ritschard, M. (2011). Song amplitude affects territorial aggression of male receivers in chaffinches. Behavioral Ecology 22(2), 310-316.
- Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space models. Biometrika 81(3), 541-553.
- Catchpole, C. K. and Slater, P. J. B. (2008). Bird Song: Biological Themes and Variations, 2nd ed. Cambridge University Press.
- Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82.
- Csiszar, I. (1975). I-divergence geometry of probability distributions and minimization problems. Annals of Probability 3(1), 146-158.
- Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the Theory of Point Processes, Vol. I. Springer.
- Goodale, E., Beauchamp, G., Magrath, R. D., Nieh, J. C. and Ruxton, G. D. (2010). Interspecific information transfer influences animal community structure. Trends in Ecology and Evolution 25(6), 354-361.
- Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika 58(1), 83-90.
- Lindsay, B. G. (1995). Mixture Models: Theory, Geometry and Applications. NSF-CBMS Regional Conference Series in Probability and Statistics 5, IMS.
- Lloyd-Smith, J. O., Schreiber, S. J., Kopp, P. E. and Getz, W. M. (2005). Superspreading and the effect of individual variation on disease emergence. Nature 438, 355-359.
- Magrath, R. D., Haff, T. M., Fallow, P. M. and Radford, A. N. (2015). Eavesdropping on heterospecific alarm calls: from mechanisms to consequences. Biological Reviews 90(2), 560-586.
- Marler, P. (2004). Bird calls: a cornucopia for communication. In Marler, P. and Slabbekoorn, H. (eds), Nature's Music, Elsevier, 132-177.
- Naguib, M. and Mennill, D. J. (2010). The signal value of birdsong: empirical evidence suggests song overlapping is a signal. Animal Behaviour 80(3), e11-e15.
- Robbins, C. S. (1981a). Effect of time of day on bird activity. Studies in Avian Biology 6, 275-286.
- Robbins, C. S. (1981b). Bird activity levels related to weather. Studies in Avian Biology 6, 301-310.
- Staicer, C. A., Spector, D. A. and Horn, A. G. (1996). The dawn chorus and other diel patterns in acoustic signaling. In Kroodsma, D. E. and Miller, E. H. (eds), Ecology and Evolution of Acoustic Communication in Birds, Cornell University Press, 426-453.
- Stowell, D., Gill, L. and Clayton, D. (2016). Detailed temporal structure of communication networks in groups of songbirds. Journal of the Royal Society Interface 13(119), 20160296.
- Templeton, C. N., Greene, E. and Davis, K. (2005). Allometry of alarm calls: black-capped chickadees encode information about predator size. Science 308(5730), 1934-1937.
- Todt, D. and Naguib, M. (2000). Vocal interactions in birds: the use of song as a model in communication. Advances in the Study of Behavior 29, 247-296.

Not run (author's decision): blind / model trials. Difficulty against the roster models is unproven.
Not run (time): local Harbor runs, profile-likelihood scans, live runs of the negative science controls.
