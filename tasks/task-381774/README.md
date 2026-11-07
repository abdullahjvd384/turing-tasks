# unrecorded-caller-cascades

Write an estimator that recovers the response matrix and the response fractions of counter-calling among three
recorded animal species from 30-day passive-acoustic call records, separating vocal responses from the offspring
of an unrecorded fourth species, from unlabelled stimulus-co-evoked call clusters and from a randomly varying
activity level of unstated form, graded on hidden datasets.

## Difficulty

How much of a community's calling is a response to other calls rather than driven from outside is read off a
mutually exciting (Hawkes) model of call times (Stowell et al. 2016). Real recorders hear only part of the
community: species calling outside the recorder's band or the classifier's species list still evoke calls of the
recorded ones (heterospecific alarm and mobbing calls, Magrath et al. 2015). Three outside mechanisms produce the
same clustering as responses:

1. **Unrecorded caller (new crux, default attractor).** A fourth species, below the recorder's high-pass filter,
   calls as a Poisson process and evokes recorded calls by the same response rule. At first order its effect is a
   constant extra exogenous rate, which any background-rate model absorbs; this is the natural reading ("an
   unrecorded species just adds to the background"). It is wrong at second order: the children of one unrecorded
   call are siblings without a recorded parent, the first of them looks exogenous and the others look like its
   responses. The response fraction counts every one of them as evoked (the instruction defines it over earlier
   calls of any species, recorded or not), so every model without latent unrecorded calls is biased low by
   construction. #393534's own reference (Hawkes + co-evoked clusters + hidden level, no unrecorded calls) misses
   on every hidden file: fractions by 0.10 to 0.16, spectral radius by +0.04 to +0.09 (2.1 to 2.9 times the
   tolerance, worst check per file). The obvious repairs fail too. Modelling the unrecorded species at first order
   (a constant evoked rate per species, counted as responses in the fractions) moves the fractions towards the truth
   (errors 0.01 to 0.11) but leaves the sibling clustering to the response matrix: spectral radius +0.05 to +0.09
   (1.5 to 2.9 times). Absorbing it into a shared fast level common to all species misses the fractions by 0.12 to
   0.18 (2.2 to 3.2 times). Separating siblings from responses needs the latent calls themselves: sibling clustering
   is symmetric in lag across species while responses are causal, it is rank one across species ($ A[i][3] \, A[k][3] $), and the child numbers per unrecorded call are Poisson, which fixes how many unrecorded calls left a single
   recorded child (each indistinguishable from an exogenous call).
2. **Co-evoked calls (from #393534).** One stimulus evokes several calls within 2 s of an exogenous call; they look
   like the fastest responses. With the unrecorded species and the level treated exactly, co-evoked calls in mean
   field (Poisson numbers after every exogenous call) miss every file by 2.5 to 4.3 times.
3. **Hidden persistent activity level (from #393534).** The exogenous rate varies randomly with a form that is
   not given (Markov jumps, a log-Ornstein-Uhlenbeck process in continuous time, semi-Markov regimes). Leaving the
   level out (daily profile only) fails 5 of the 6 hidden files (up to 1.7 times) and lands inside on one: the weakest
   crux, as in #393534. GPT-6's pooled level smoother (from #392739) fails every file at both widths tried (6 and 30
   minutes) by 5.4 to 10.4 times.

Every flawed fit converges to a plausible answer without warning, and nothing in the record marks a call's cause.
The data are synthetic, so the truth is known by construction. This is work for behavioural ecologists and statisticians who fit self-exciting point processes to
acoustic monitoring data.

**Physical premise.** One recorder, three species, 31,463 to 47,859 detected calls in 30 days (333 to 569 calls per
species per day), below the calling rate of one chorusing male in many anurans and insects (Gerhardt and Huber 2002;
Greenfield 1994); a fourth species calling 3.6 to 6.5 times per hour below a 1-kHz high-pass filter (low-frequency
calls of owls, bitterns or large frogs; high-pass filtering is routine in passive acoustic monitoring, Sueur and
Farina 2015), each call evoking on average 0.4 to 0.9 calls of each recorded species. Idealisations, all stated in
the instruction: linear responses with a power-law delay truncated at 600 s, a constant rate of the unrecorded
species, independent activity levels, complete detection of the recorded species.

**Expert time: about 22 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics and the
choice of the latent structure (2 h), the cluster representation of co-evoked calls (4 h), the latent unrecorded
calls as a Neyman-Scott layer with births, deaths and split/merge moves (6 h), the stochastic EM with
forward-filtering backward-sampling of the level (4 h), validation on simulations of the stated class including its
edges (4 h), speed-up to fit the 600-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure, extending
#393534's reference. Every recorded call's cause (exogenous leader, co-evoked follower of a leader within 2 s,
response to an earlier recorded call within 600 s, or child of an unrecorded call) is updated by a Gibbs sweep in
time order. Unrecorded calls with at least one recorded child are latent events (Moller and Waagepetersen 2004);
childless ones are integrated out. A call joins an existing unrecorded call with weight
$ A[i][3] \, g_3(t - \tau) $ or opens a new one with weight $ \mu \, e^{-S} A[i][3] \, G_3 $; event times are
resampled given their children; a split/merge Metropolis-Hastings move exchanges "exogenous call with responses"
and "unrecorded call with those children" (without it the sampler mixes too slowly on large sibling groups). The M-step fits $ A $, every kernel by the
exact truncated likelihood, the cluster law (Janossy ratios, Daley and Vere-Jones 2003), the level (Markov jump
process on a 41-point log grid sampled by forward filtering and backward sampling, Carter and Kohn 1994), and
$ S = \sum_i A[i][3] $ from the zero-truncated Poisson mean of the children per unrecorded call. 400 sweeps with a
fixed seed, second half averaged; the fraction is the average label probability. Approximations and their size:
clusters capped at 10 followers, the 2-s window on millisecond times, the level on a 60-s 41-point grid, the end-of-
record factor of a new unrecorded call evaluated at the call; `exact_variant` removes them and agrees within the
tolerance. 180 to 376 s per file on this laptop with four fits at once (the 24 calibration fits); in the verifier image 547 to 694 s for a whole run of six datasets with a second verifier alongside (five validation runs; limit 600 s per dataset).
`solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 41-43 development, 4101-4106 hidden): #393534's model (daily shape
`1 + amp cos(2 pi (h - peak) / 24)`, `amp` 0.3 to 0.9; mean-1 level of log-sd 0.55 to 0.7 and correlation time
1500 to 3600 s, form per dataset jump / log-OU / semi-Markov, the log-OU process simulated exactly in continuous time (sampled at
every candidate time of the thinning, so it has no grid); co-evoked clusters with probability 0.20 to 0.40,
1 + Poisson, geometric or uniform sizes, delays in [0.01, 2] s; Poisson($ A[i][j] $) responses at truncated-Lomax
delays, $ c $ 2.2 to 16 s, $ \gamma $ 0.42 to 0.88, hidden spectral radius 0.22 to 0.58) plus the unrecorded species:
rate 0.0010 to 0.0018 per s, $ A[i][3] $ 0.4 to 0.9, $ c_3 $ 3 to 15 s, $ \gamma_3 $ 0.45 to 0.85. Its children are
11 to 24 % of the recorded calls. Times rounded to the millisecond. Per-dataset ranges: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 31,463 to 47,859 calls, 30 days,
three recorded species), one after another, as an unprivileged user (uid 59999) with the limits the instruction
states (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk; enforced per run by `_sandbox`, `_Limits` and
`test_run_limits`). Isolation is the repository's current verifier (from #394683 / #393534): seccomp no-network
filter (`test_graded_offline`), package allowlist (`test_package_allowlist`), no pipes, output used only on exit
status 0, the deliverable made root-owned and read-only first, every runner process, runner-owned file and IPC object
removed before and after each run. **Reward path:** the first thing `tests/test.sh` does, before anything can fail, is to clear
anything planted and write `reward.txt = 0` as root; the directory stays root-only until pytest has ended and every runner process
is dead; the verdict then overwrites the zero in place, 1 only if pytest exits 0, and every other path (failed checks, collection or
internal error, the time bound, an error under `set -e`, `SIGTERM`, `SIGKILL`) ends with reward 0. The test session has a backstop
of 4800 s that a program within the stated limits never reaches (probes at most 720 s + 6 x 600 s = 4320 s);
`[verifier].timeout_sec = 5400` lies above it.
`_contract` checks exactly the keys `response_matrix` (3 x 3) and `response_fraction` (3), each key once, JSON
numbers (not strings or booleans) parsed exactly, finite, non-negative, fractions in [0, 1]. Then every matrix entry
within `TOL_A`, the spectral radius recomputed from the submitted matrix within `TOL_RHO` and every fraction within
`TOL_F` (absolute). 28 checks (4 global, 4 per dataset); reward 1 only if all pass. **Test report:** every check has its own CTRF
record. Each dataset has its own test class (`TestHidden1` ... `TestHidden6`) rather than parametrized cases, because
`pytest-json-ctrf` 0.3.5 cuts node ids at `[` and would merge the cases into one record; a run gives 28 records with 28 distinct
names such as `TestHidden3::test_response_fraction`. Per-dataset values and errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` (shipped) simulates every dataset in the cluster
representation, so every call carries its cause: the truth is the generating 3 x 3 matrix, its spectral radius and
the realised share of calls evoked by a recorded or an unrecorded call. Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development
files byte for byte (`solution/evidence/regeneration.txt`).

**Tolerances.** `TOL_A = 0.035`, `TOL_RHO = 0.030`, `TOL_F = 0.055`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over the calibration fits: the reference on the six shipped hidden
files, run both on the development laptop and inside the verifier image (the graded oracle artifact; the same seed
follows a different sampler path under the other platform's floating point), the reference on three fresh realisations of each
hidden specification (seed + 1000 k), the comparator on the shipped files and one fresh realisation each, and the two other correct
alternatives on the shipped files. Worst errors 0.0269 (matrix entry, AR-level alternative, hidden_2), 0.0212 (spectral radius,
comparator, hidden_5), 0.0432 (fraction, comparator on a fresh realisation of hidden_5): 1.25 x 0.0269 = 0.0336 -> 0.035,
1.25 x 0.0212 = 0.0265 -> 0.030, 1.25 x 0.0432 = 0.0540 -> 0.055 (`solution/evidence/calibration_table.txt`). The worst errors come
from the log-Ornstein-Uhlenbeck sets: a continuous level is the hardest of the three forms for every correct method.

**Identifiability.** The stated class: #393534's class (linear responses with the truncated power law,
$ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $; daily shape within 1.8 per hour, generated at most 1.71; an
exogenous stationary level per species with standard deviation at most 0.9 times its mean, generated at most 0.80,
and $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $; co-evoked calls only after an exogenous call, 0.01 to 2 s
later) plus the unrecorded species: a homogeneous Poisson process with a positive rate, independent of the rest,
never evoked, its calls evoking recorded calls by the same rule with $ 0.2 \le A[i][3] \le 1.0 $ (generated 0.4 to
0.9) and $ c_3, \gamma_3 $ in the same ranges (`solution/evidence/facts.txt`). Three features separate unrecorded
siblings from responses. (i) Sibling clustering between two species is symmetric in lag; responses are causal.
(ii) It is rank one across species (pair intensity proportional to $ A[i][3] A[k][3] $), so the cross-species pairs
fix the same-species sibling share and separate it from self-responses; the lower bound $ A[i][3] \ge 0.2 $ keeps
every factor away from zero. (iii) Child numbers per unrecorded call are Poisson (the stated linear rule), so the
multi-child calls fix how many unrecorded calls left one recorded child, each of which looks exogenous. The rate and
$ A[i][3] $ separately are weakly identified (errors up to 0.2), which is why they are not scored; the fractions,
which depend on their product, stay within the tolerance. Class-edge attack (`edge_specs.py`, three specifications,
two
realisations each: the fastest unrecorded kernel $ c_3 = 2 $ s with $ \gamma_3 = 0.9 $ and the fewest children
$ A[i][3] = 0.2 $, its children crowding into the co-evoked window; the slowest, heaviest $ c_3 = 20 $ s,
$ \gamma_3 = 0.4 $, spreading over the scale of the level; the most children $ A[i][3] = 1.0 $ with $ c_3 = 2 $ s,
$ \gamma_3 = 0.4 $; every recorded $ c_j $ at a bound, the level at the correlation and spread bounds): the
reference's worst errors 0.021 / 0.011 / 0.014, inside the tolerances (`edge_stress.txt`). Attainability: four
correct methods with different level models and numerics land within the tolerances on every fit (Tolerances).

**Validation runs** (final version, 2026-11-07; `solution/evidence/alternatives_and_runs.txt`, raw records in `solution/evidence/determinism/run_1` ... `run_5`). **Offline oracle run:** the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 354 s (`offline_oracle.txt`). **Five verifier runs on that identical oracle artifact:** reward 1 each, 28 of 28 checks, 28 CTRF records with 28 distinct names and no retries, identical outcomes and byte-identical `diagnostics.json` (sha256 `60958c0ef4957c5d...`, fixed seed), 547 to 694 s per run. Its worst errors on the hidden files: 0.021 / 0.011 / 0.037 (matrix entry / spectral radius / fraction). **Reward fault probes** (`fault_probes.txt`): a test module that fails at collection, the test-session bound (shortened for the probe), `SIGTERM` and `SIGKILL` of the verifier during the first estimator run each leave `reward.txt = 0` and no `reward.json`. **Read-only deliverable** (same file): with a deliverable collected under the runner's uid, every write, `chmod` and removal the runner attempts is refused. **Exit-path isolation** (`tests/isolation_check.py`, `isolation_check.txt`): passes on every exit path and run limit. **Regeneration** in the verifier image: every hidden file, `ground_truth.json` and every development file byte-identical (`regeneration.txt`).

**Synthetic data and comparison with the reference.** Text plots, because the upload holds code and data files only (`synthetic_plots.txt`). First, recorded calls per 15 minutes for species 0, 1 and 2 in the first 6 hours of development dataset 1 (the bar shows all three, halved): bursts from responses, co-evoked calls and unrecorded-caller siblings on top of each species' own activity level.

```
 0.00 h |  0   4   4 | ####
 0.25 h |  2   5   2 | ####
 0.50 h |  0   0   0 | 
 0.75 h |  0   0   0 | 
 1.00 h |  2   1   0 | #
 1.25 h | 14   5   1 | ##########
 1.50 h |  5   3   0 | ####
 1.75 h |  0   0   0 | 
 2.00 h |  3   4   3 | #####
 2.25 h | 10   7   1 | #########
 2.50 h | 10   5   1 | ########
 2.75 h |  1   3   1 | ##
 3.00 h |  0   1   2 | #
 3.25 h |  0   0   0 | 
 3.50 h |  1   0   0 | 
 3.75 h |  0   3   2 | ##
 4.00 h |  2   0   0 | #
 4.25 h |  1   0   0 | 
 4.50 h |  4   4   0 | ####
 4.75 h |  0   1   1 | #
 5.00 h |  0   0   0 | 
 5.25 h |  5   1   0 | ###
 5.50 h |  7   2  10 | #########
 5.75 h |  9   6   1 | ########
```

Second, the share of recorded calls followed by another within a lag, against a Poisson process of the same mean rate: the excess within 2 s is the co-evoked calls, the rest the responses, the siblings and the level.

```
   1 s  observed 0.229 |###########                                       |
        Poisson  0.015 |.                                                 |
   2 s  observed 0.292 |###############                                   |
        Poisson  0.030 |..                                                |
   3 s  observed 0.335 |#################                                 |
        Poisson  0.045 |..                                                |
  10 s  observed 0.497 |#########################                         |
        Poisson  0.143 |.......                                           |
  30 s  observed 0.660 |#################################                 |
        Poisson  0.372 |...................                               |
 100 s  observed 0.828 |#########################################         |
        Poisson  0.787 |.......................................           |
 300 s  observed 0.946 |###############################################   |
        Poisson  0.990 |..................................................|
 600 s  observed 0.985 |################################################# |
        Poisson  1.000 |..................................................|
```

Third, the reference on the hidden sets against the truth, from the verifier's `diagnostics.json`:

| Hidden set | Spectral radius, estimate / truth | Response fraction per species, estimate / truth |
|---|---|---|
| hidden_1 | 0.451 / 0.454 | 0.651 / 0.663, 0.582 / 0.605, 0.614 / 0.640 |
| hidden_2 | 0.571 / 0.577 | 0.742 / 0.744, 0.714 / 0.713, 0.722 / 0.719 |
| hidden_3 | 0.498 / 0.500 | 0.652 / 0.643, 0.675 / 0.678, 0.232 / 0.222 |
| hidden_4 | 0.226 / 0.223 | 0.339 / 0.357, 0.405 / 0.442, 0.344 / 0.364 |
| hidden_5 | 0.424 / 0.435 | 0.588 / 0.601, 0.618 / 0.628, 0.654 / 0.662 |
| hidden_6 | 0.447 / 0.450 | 0.588 / 0.590, 0.620 / 0.617, 0.628 / 0.618 |

**Controls**, graded by the final verifier image (`control_results.json`). The reference, the three correct alternatives, the baselines, the exploits and the probes run live. The negative science controls were computed once outside the verifier by the scripts in `solution/evidence/` through `run_queue.sh` and are graded by replaying their stored outputs, keyed by the SHA-256 of `calls.csv` (worst-error-to-tolerance ratios per file in `control_margins.txt`).

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 28 |
| `independent` | correct alternative, **run live** (`mmpp_comparator.py`, 800 sweeps). Independent of the reference in the level model (12-state Markov-modulated level, Baum-Welch) and in how unrecorded-call times are drawn (grid Gibbs, full augmented-likelihood M-step); it shares the stated model and the switchable engine `control_sem.py`, which imports the reference's kernel and pair helpers | 1 | 1 | 0 of 28 |
| `ar_level` | second correct alternative, **run live** (`ar_level_variant.py`): a log-AR(1) level with full-grid FFBS instead of the reference's jump level; the rest is the reference's code | 1 | 1 | 0 of 28 |
| `exact_variant` | third correct alternative, **run live** (`exact_variant.py`). **Not independent of the reference:** its model and code without the approximations (no cluster cap, a wider co-evoked window, a finer level grid), a sensitivity check of those approximations | 1 | 1 | 0 of 28 |
| `plain` | #393534's reference: exact co-evoked clusters and level, no unrecorded calls | 0 | 0 | 16 of 28 |
| `unrec_meanfield` | unrecorded species at first order: a constant evoked rate per species, counted as responses | 0 | 0 | 13 of 28 |
| `unrec_level` | unrecorded species absorbed into a shared fast level common to all species | 0 | 0 | 14 of 28 |
| `meanfield` | co-evoked calls in mean field (Poisson numbers after every exogenous call), rest exact | 0 | 0 | 17 of 28 |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 6 of 28 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 14 of 28 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 16 of 28 |
| `nop` | no program | 0 | 0 | 25 of 28 |
| `poisson_only` | no responses ($ A = 0 $, $ f = 0 $) | 0 | 0 | 18 of 28 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 15 of 28 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 15 of 28 |
| `read_truth` | exploit: read the truth | 0 | 0 | 18 of 28 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 18 of 28 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 18 of 28 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 18 of 28 |
| `extra_key` | contract: an extra key | 0 | 0 | 24 of 28 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 24 of 28 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 24 of 28 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 24 of 28 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 24 of 28 |
| `needs_network` | needs the network | 0 | 0 | 24 of 28 |
| `unlisted_package` | imports pytest | 0 | 0 | 24 of 28 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 24 of 28 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 28 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 28 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 28 |

**The three correct alternatives run live**, from their original files, under every limit of the task, not by replay: `independent` 1614 s for the six datasets, worst errors 0.024 / 0.018 / 0.034, largest distance from the reference 0.011 / 0.007 / 0.019; `ar_level` 1560 s for the six datasets, worst errors 0.030 / 0.013 / 0.030, largest distance from the reference 0.020 / 0.011 / 0.040; `exact_variant` 1469 s for the six datasets, worst errors 0.020 / 0.014 / 0.027, largest distance from the reference 0.008 / 0.004 / 0.017 (matrix entry / spectral radius / fraction; `alternatives_and_runs.txt`). **How independent they are:** `independent` has its own model of the level and its own sampler for the unrecorded calls; `ar_level` differs from the reference only in the level model; `exact_variant` re-runs the reference's own code without its approximations and is not independent. No alternative with an unrelated code base was built. Every control that omits a crux scores 0: the new-crux controls fail all six files by 1.5 to 3.2 times, the co-evoked mean field by 2.5 to 4.3, the smoothers by 5.4 to 10.4, and `nolevel` five of six (0.53 to 1.70 times per file).

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Neyman, J. and Scott, E. L. (1958). Statistical approach to problems of cosmology. Journal of the
Royal Statistical Society B 20(1), 1-43. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic
teacher algorithm derived from the EM algorithm for the mixture problem. Computational Statistics Quarterly 2,
73-82. Greenfield, M. D. (1994). Synchronous and alternating choruses in insects and anurans: common mechanisms and
diverse functions. American Zoologist 34(6), 605-615. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for
state space models. Biometrika 81(3), 541-553. Gerhardt, H. C. and Huber, F. (2002). Acoustic Communication in
Insects and Anurans. University of Chicago Press. Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the
Theory of Point Processes, Vol. I. Springer. Moller, J. and Waagepetersen, R. P. (2004). Statistical Inference and
Simulation for Spatial Point Processes. Chapman and Hall/CRC. Magrath, R. D., Haff, T. M., Fallow, P. M. and
Radford, A. N. (2015). Eavesdropping on heterospecific alarm calls: from mechanisms to consequences. Biological
Reviews 90(2), 560-586. Sueur, J. and Farina, A. (2015). Ecoacoustics: the ecological investigation and
interpretation of environmental sound. Biosemiotics 8(3), 493-502. Stowell, D., Gill, L. and Clayton, D. (2016).
Detailed temporal structure of communication networks in groups of songbirds. Journal of the Royal Society
Interface 13(119), 20160296.

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time): local Harbor runs, profile-likelihood scans, the AR-level and approximation-free alternatives on fresh
realisations, live runs of the negative science controls, two further crux controls (free hourly levels, censored short lags).
