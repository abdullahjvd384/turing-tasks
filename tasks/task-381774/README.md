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
   on every hidden file: fractions by 0.10 to 0.16, spectral radius by +0.05 to +0.10 (2.5 to 4.7 times the
   tolerance, worst check per file). The obvious repairs fail too. Modelling the unrecorded species at first order
   (a constant evoked rate per species, counted as responses in the fractions) moves the fractions towards the truth
   (errors 0.01 to 0.09) but leaves the sibling clustering to the response matrix: spectral radius +0.05 to +0.10
   (2.7 to 4.7 times). Absorbing it into a shared fast level common to all species misses the fractions by 0.11 to
   0.18 (2.4 to 4.2 times). Separating siblings from responses needs the latent calls themselves: sibling clustering
   is symmetric in lag across species while responses are causal, it is rank one across species ($ A[i][3] \, A[k][3] $), and the child numbers per unrecorded call are Poisson, which fixes how many unrecorded calls left a single
   recorded child (each indistinguishable from an exogenous call).
2. **Co-evoked calls (from #393534).** One stimulus evokes several calls within 2 s of an exogenous call; they look
   like the fastest responses. With the unrecorded species and the level treated exactly, co-evoked calls in mean
   field (Poisson numbers after every exogenous call) miss every file by 2.2 to 4.8 times.
3. **Hidden persistent activity level (from #393534).** The exogenous rate varies randomly with a form that is
   not given (Markov jumps, log-Ornstein-Uhlenbeck, semi-Markov regimes). Leaving the level out (daily profile only)
   fails 4 of the 6 hidden files (up to 2.6 times) and lands inside on two: the weakest crux, as in #393534. GPT-6's
   pooled level smoother (from #392739) fails every file at both widths tried (6 and 30 minutes) by 8 to 16 times.

Every flawed fit converges to a plausible answer without warning, and nothing in the record marks a call's cause.
The data are synthetic, so the truth is known by construction. This is work for behavioural ecologists and statisticians who fit self-exciting point processes to
acoustic monitoring data.

**Physical premise.** One recorder, three species, 32,122 to 47,859 detected calls in 30 days (330 to 570 calls per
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
tolerance. 160 to 376 s per file on this laptop with four fits at once (the 24 calibration fits); in the verifier
image 486 to 763 s for a whole run of six datasets (five validation runs; limit 600 s per dataset).
`solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 41-43 development, 4101-4106 hidden): #393534's model (daily shape
`1 + amp cos(2 pi (h - peak) / 24)`, `amp` 0.3 to 0.9; mean-1 level of log-sd 0.55 to 0.7 and correlation time
1500 to 3600 s, form per dataset jump / log-OU / semi-Markov; co-evoked clusters with probability 0.20 to 0.40,
1 + Poisson, geometric or uniform sizes, delays in [0.01, 2] s; Poisson($ A[i][j] $) responses at truncated-Lomax
delays, $ c $ 2.2 to 16 s, $ \gamma $ 0.42 to 0.88, hidden spectral radius 0.22 to 0.58) plus the unrecorded species:
rate 0.0010 to 0.0018 per s, $ A[i][3] $ 0.4 to 0.9, $ c_3 $ 3 to 15 s, $ \gamma_3 $ 0.45 to 0.85. Its children are
11 to 24 % of the recorded calls. Times rounded to the millisecond. Per-dataset ranges: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 32,122 to 47,859 calls, 30 days,
three recorded species), one after another, as an unprivileged user (uid 59999) with the limits the instruction
states (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk; enforced per run by `_sandbox`, `_Limits` and
`test_run_limits`). Isolation is the repository's current verifier (from #394683 / #393534): seccomp no-network
filter (`test_graded_offline`), package allowlist (`test_package_allowlist`), no pipes, output used only on exit
status 0, every runner process, runner-owned file and IPC object removed before and after each run, a root-only
reward directory with a protected zero (`reward.txt = 0` from before pytest until the final verdict). The test
session has a backstop of 4800 s (`tests/test.sh`) that a program within the stated limits never reaches (120 s
network probe + 300 s package probe + 6 x 600 s = 4020 s); `[verifier].timeout_sec = 5400` lies above it.
`_contract` checks exactly the keys `response_matrix` (3 x 3) and `response_fraction` (3), each key once, JSON
numbers (not strings or booleans) parsed exactly, finite, non-negative, fractions in [0, 1]. Then every matrix entry
within `TOL_A`, the spectral radius recomputed from the submitted matrix within `TOL_RHO` and every fraction within
`TOL_F` (absolute). 28 checks (4 global, 4 per dataset); reward 1 only if all pass. Per-dataset values and errors go
to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` (shipped) simulates every dataset in the cluster
representation, so every call carries its cause: the truth is the generating 3 x 3 matrix, its spectral radius and
the realised share of calls evoked by a recorded or an unrecorded call. Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development
files byte for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.030`, `TOL_RHO = 0.020`, `TOL_F = 0.050`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over 48 fits: the reference on the six shipped hidden
files, run both on the development laptop and inside the verifier image (the graded oracle artifact; the same seed
follows a different sampler path under the other platform's floating point; the worst errors of the two runs differ
by up to 0.0063),
the reference on three fresh realisations of each hidden specification (seed + 1000 k), and the three correct
alternatives (below) on the shipped files. Worst errors 0.0238 (matrix entry, reference), 0.0141 (spectral radius,
AR-level alternative), 0.0373 (fraction, reference in the verifier image, hidden_4): 1.25 x 0.0238 = 0.0298 ->
0.030, 1.25 x 0.0141 = 0.0176 -> 0.020, 1.25 x 0.0373 = 0.0466 -> 0.050
(`solution/evidence/calibration_table.txt`).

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
reference's worst errors 0.021 / 0.014 / 0.035, inside the tolerances (`edge_stress.txt`). Attainability: four
correct methods with different level models and numerics land within the tolerances on every fit (Tolerances).

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image
(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256
identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 755 s with the laptop
fully loaded. Five verifier runs on that identical oracle artifact: reward 1 each (28 of 28 checks), 486 to 763 s
per run of six datasets, identical pytest outcomes and byte-identical `diagnostics.json` (the reference uses a fixed
seed). Its errors on the hidden files: at most 0.0144 (matrix entry), 0.0048 (spectral radius), 0.0373 (fraction).
Reward fault probes: a test module that fails to import, the test-session backstop (shortened for the probe),
SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`. The exit-path
isolation check passes on every path (ok, crash, missing and invalid output, timeout, CPU, memory and disk limits).

**Controls** (science controls and the three correct alternatives computed once outside the verifier by the scripts
in `solution/evidence/` through `run_queue.sh`, graded in the verifier image by replaying their stored outputs,
keyed by the SHA-256 of `calls.csv`; baselines, exploits and probes run live; `control_results.json`;
worst-error-to-tolerance ratios per file in `control_margins.txt`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | ORACLE_REWARD | ORACLE_FAILED |
| `independent` | comparator (`mmpp_comparator.py`): 12-state Markov-modulated level, grid Gibbs for unrecorded-call times, full augmented-likelihood M-step, 800 sweeps | 1 | 1 | 0 of 28 |
| `ar_level` | second correct alternative (`ar_level_variant.py`): log-AR(1) level, full-grid FFBS | 1 | 1 | 0 of 28 |
| `exact_variant` | third correct alternative (`exact_variant.py`): the reference without its approximations | 1 | 1 | 0 of 28 |
| `plain` | #393534's reference: exact co-evoked clusters and level, no unrecorded calls | 0 | 0 | 17 of 28 |
| `unrec_meanfield` | unrecorded species at first order: a constant evoked rate per species, counted as responses | 0 | 0 | 13 of 28 |
| `unrec_level` | unrecorded species absorbed into a shared fast level common to all species | 0 | 0 | 16 of 28 |
| `meanfield` | co-evoked calls in mean field (Poisson numbers after every exogenous call), rest exact | 0 | 0 | 16 of 28 |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 7 of 28 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 14 of 28 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 16 of 28 |
| `nop` | no program | 0 | 0 | 25 of 28 |
| `poisson_only` | no responses ($ A = 0 $, $ f = 0 $) | 0 | 0 | 18 of 28 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 16 of 28 |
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

Three correct methods that differ from the oracle score 1: the comparator and two correct alternatives. Every
control that omits a crux scores 0: the new-crux controls fail all six files by 2.4 to 4.7 times; `nolevel` fails
four of six (0.59 to 2.56 times per file).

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
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans, the correct alternatives on
fresh realisations, two further crux controls (free hourly levels, censored short lags).
