# vocal-response-cascades

Write an estimator that recovers the response matrix and the response fractions of counter-calling among three
animal species from 30-day passive-acoustic call records, separating vocal responses from unlabelled
stimulus-co-evoked call clusters and from a randomly varying activity level of unstated form, graded on hidden
datasets.

## Difficulty

How much of a community's calling is a response to other calls (counter-calling, chorus contagion) rather than
driven from outside is a central question of acoustic communication networks; it is read off a mutually exciting
(Hawkes) model of call times (Stowell et al. 2016), whose response matrix and spectral radius measure how strongly
calls propagate. Two outside mechanisms produce the same clustering as responses:

1. **Co-evoked calls (new crux, default attractor).** One stimulus (a passing predator, a sudden noise) evokes
   several calls, often of several species, within 2 s; heterospecific alarm calling is the textbook case (Magrath et
   al. 2015). The record does not mark them, and they look like the fastest responses. A Hawkes fit with the
   correct hidden-level model (the #381730 reference adapted to a continuous record) reads them as responses: on the
   six hidden files its worst check is off by 0.14 to 0.46 (spectral radius +0.11 to +0.35). The obvious repairs
   fail too. Excluding lags of 2 s or less from the responses and correcting with the stated kernel loses the fast
   lags that carry the direction of the responses (0.08 to 0.17). A co-evoked term in mean field (Poisson numbers of
   co-evoked calls after every exogenous call) misses the burstiness of the clusters (0.04 to 0.09 on every file).
   Separating the two needs the latent cluster structure: a co-evoked call can only follow an exogenous call,
   cluster sizes have their own (unstated) law, and the stated power-law kernel fixes how much response mass falls
   inside 2 s.
2. **Hidden persistent activity level (from #381730).** The exogenous call rate varies randomly with a form that is
   not given and differs between datasets (Markov jumps, a log-Ornstein-Uhlenbeck process, semi-Markov regimes);
   only a correlation and a spread bound are stated. Leaving the level out (daily profile only) misses every file by
   0.04 to 0.07, free hourly levels by 0.05 to 0.10. This crux is the weaker one: those two controls fail every
   file, but by only 1.10 to 1.61 and 1.40 to 2.57 times the tolerance (worst check per file); the co-evoked
   shortcuts miss by 3.0 to 11.7 times, mean field by 1.06 to 2.30. GPT-6's pooled level smoother (from #392739)
   fails at both widths tried (6 and 30 minutes) by 0.17 to 0.47.

Every flawed fit converges to a plausible answer without any warning sign; nothing in the record marks a call as
co-evoked or exogenous. The data are synthetic, so the truth is known by construction. This is work for
behavioural ecologists and statisticians who fit self-exciting point processes to animal communication data.

**Physical premise.** One recorder, three species, 26,755 to 45,497 detected calls in 30 days: 300 to 500 calls per
species per day, one call every three to five minutes on average per species, below the calling rate of a single
chorusing male in many anurans and insects, which often calls several times per minute (Gerhardt and Huber 2002;
Greenfield 1994). Co-evoked calls within 2 s of the first call match the near-simultaneous onset of disturbance and
alarm calling; response delays of seconds (scale `c` 2.2 to 16 s) match counter-calling; an activity level that
persists for 25 to 60 minutes with a daily cycle (amplitude 0.3 to 0.9) matches weather- and motivation-driven calling
activity (Sueur and Farina 2015). Idealisations of the model, all stated in the instruction: the response delay is a
power law truncated at 600 s, every call (whatever its cause) evokes responses by the same linear rule, the species'
activity levels are independent, and detection is complete.

**Expert time: about 18 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics and the
choice of the latent structure (2 h), the cluster representation of co-evoked calls with an unrestricted size law
(4 h), the stochastic EM with forward-filtering backward-sampling of the level (6 h), validation on simulations of the
stated class including its edges (4 h), speed-up to fit the 600-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure: every call's cause
(exogenous leader, co-evoked follower of an earlier leader within 2 s, or response to an earlier call within 600 s)
is updated by a Gibbs sweep in time order. Clusters have an unrestricted size law (`p_n`, `n = 0..10`, entering
through Janossy-density ratios `(n + 1) p_{n+1} / p_n`; Daley and Vere-Jones 2003), a free follower-species matrix
and a delay histogram on (0, 2] s. The activity level is a Markov jump process on a 41-point log grid; its path is
sampled by forward filtering and backward sampling (Carter and Kohn 1994) from the exogenous calls; a 24-bin daily
profile per species. Each sweep ends with the M-step: $ A $ and $ (c_j, \gamma_j) $ by the exact truncated
likelihood within the stated ranges with end-of-record censoring, the cluster law, the profile, the level parameters.
400 sweeps with a fixed seed (deterministic), the second half averaged; the response fraction is the average label
probability. Approximations and their size: clusters are capped at 10 followers (generated laws exceed 10 for at most
0.6 % of clusters, on hidden_2: about 0.1 % of its calls); the 2-s window is applied to millisecond-rounded times (a
follower within 1 ms of 2 s, at most 0.05 % of followers, cannot be assigned); the level lives on a 60-s, 41-point
grid. `exact_variant` below removes all three and agrees within the tolerance. 84 to 233 s per file on this laptop
with three fits at once, 55 to 150 s per file in the verifier image (the five validation runs, under varying
laptop load; limit 600 s). `solution/solve.sh` installs it and
runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 31-33 development, 3101-3106 hidden): three species, 30 continuous
days. Exogenous calls are a Cox process `L_i(t) m_i s_i(hour)` with `s_i(h) = 1 + amp_i cos(2 pi (h - peak_i) / 24)`
(`amp` 0.3 to 0.9) and a mean-1 level per species of log-sd 0.55 to 0.7 and correlation time 1500 to 3600 s (form
per dataset: jump, log-OU, semi-Markov with gamma(3) regimes), started stationary. With probability 0.20 to 0.40 the
stimulus of an exogenous call evokes 1 + Poisson(1.0 to 1.5), geometric (mean 1.8 to 2.5) or uniform (1 to 3..5)
further calls at delays in [0.01, 2] s (exponential, uniform or beta shapes), species from a mixing matrix with
diagonal 0.6 to 0.85. Every call evokes Poisson($ A[i][j] $) responses at truncated-Lomax delays (hidden files:
spectral radius 0.22 to 0.58, $ c $ 2.2 to 16 s, $ \gamma $ 0.42 to 0.88). Times are rounded to the millisecond.
Ranges per dataset: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 26,755 to 45,497 calls, 30 days,
three species), one after another, as an unprivileged user (uid 59999) with the limits the instruction states (600 s
per run, 2 CPUs, 4096 MB, 10240 MB of disk). Isolation is the repository's current verifier (from #393448 / #393474):
seccomp no-network filter (`test_graded_offline`), package allowlist (`test_package_allowlist`), no pipes, output used
only on exit status 0, every runner process, runner-owned file and IPC object removed before and after each run, a
root-only reward directory with a protected zero (`reward.txt = 0` from before pytest until the final verdict,
rewritten on every abort path). The whole test session has a backstop of 4800 s (`tests/test.sh`) that a program
within the stated limits can never reach: the longest such session is 120 s (network probe) + 300 s (package probe)
+ 6 x 600 s = 4020 s plus a few seconds of cleanup per run, so the instruction states that no limit applies to the
combined time of the runs; `[verifier].timeout_sec = 5400` lies above the backstop. `_contract` checks exactly the
keys `response_matrix` (3 x 3) and `response_fraction` (3), each key once, JSON numbers (not strings or booleans)
parsed exactly, finite, non-negative, fractions in [0, 1]. Then every matrix entry within `TOL_A`, the spectral
radius recomputed from the submitted matrix within `TOL_RHO` and every fraction within `TOL_F` (absolute). The reward
is 1 only if all 27 checks pass. Per-dataset values and errors go to `/logs/verifier/diagnostics.json` (never read by
Harbor).

**Source of the expected values.** `tests/generate_data.py` (shipped for review) simulates every dataset in the
cluster representation, so every call carries its cause: the truth is the generating $ A $, its spectral radius and
the realised share of response calls per species. Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development
files byte for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.035`, `TOL_RHO = 0.030`, `TOL_F = 0.040`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over 60 fits: the reference on the six shipped hidden
files and on three fresh realisations of each hidden specification (seed + 1000 k), and the three correct
alternatives (below) on the shipped files and one fresh realisation each. Worst errors 0.0265 (matrix entry), 0.0219
(spectral radius), 0.0303 (fraction), all from the AR-level alternative: 1.25 x 0.0265 = 0.0331 -> 0.035,
1.25 x 0.0219 = 0.0274 -> 0.030, 1.25 x 0.0303 = 0.0379 -> 0.040 (`solution/evidence/calibration_table.txt`). The
reference alone: worst 0.022 / 0.016 / 0.018.

**Identifiability.** The stated class: linear responses with the truncated power law of the stated ranges
($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s); exogenous calls with a daily shape (largest
over smallest within any hour at most 1.8; generated at most 1.71) times an exogenous, stationary level, independent
between species, with standard deviation at most 0.9 times its mean (generated at most 0.80) and
$ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ (generated: jump and semi-Markov regimes of mean length 1500 to
3600 s, log-OU with slope at most 0.80/1200 at lag 0); co-evoked calls only after an exogenous call, 0.01 to 2 s
later on the true times, with a law that may depend on the species of the exogenous call but not on time or level
(`solution/evidence/facts.txt`). Three features separate the mechanisms. (i) Outside 2 s only responses and the level
create clustering, and the level cannot decorrelate faster than $ u/1200 $: a persistent level, with a bound that
excludes level changes on the scale of the kernel. (ii) Inside 2 s the stated kernel family fixes the response mass
from its shape beyond 2 s, because $ c_j \ge 2 $ s keeps the kernel smooth on the window. In a first prototype with
$ c_j $ down to 1 s, the approximate fits that attempt the split (mean field, censored short lags) stayed biased by
0.09 to 0.16 with $ c_j $ pinned at its lower bound; the exact-structure fit was not run on that design, so the stated
$ c_j \ge 2 $ s is a design choice that was validated, not a bound shown to be necessary. (iii) Co-evoked calls
attach only to exogenous calls, so the fast excess after response calls measures fast responses alone. Class-edge
attack (`edge_specs.py`, two specifications at the edges, every $ c_j = 2 $ s, $ \gamma $ at both bounds, the least
bursty cluster law (1 + Poisson(0.3)) and co-evoked calls piled up at the end of the window (beta(4, 1)), the level at
both the correlation and the spread bound, two realisations each): the reference's worst errors 0.019 / 0.014 / 0.012
(`edge_stress.txt`). Attainability on every hidden file: four correct methods with different level models and
numerics land within the tolerances on every fit (Tolerances).

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 433 s. Five verifier runs on that identical oracle artifact: reward 1 each (27 of 27 checks), 423 to 894 s per run of six datasets, identical pytest outcomes and byte-identical `diagnostics.json` (the reference uses a fixed seed). Its errors on the hidden files: at most 0.022 (matrix entry), 0.009 (spectral radius), 0.015 (fraction). Reward fault probes: a test module that fails to import, the test-session backstop (shortened to 20 s for the probe), SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok, crash, missing and invalid output, timeout).

**Controls** (science controls and the three correct alternatives computed once outside the verifier by the scripts
in `solution/evidence/` through `run_queue.py`, graded in the verifier image by replaying their stored outputs,
keyed by the SHA-256 of `calls.csv`; baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 27 |
| `independent` | structurally independent correct method (`mmpp_comparator.py`): 12-state Markov-modulated level, free values and transitions (Baum-Welch, persistence bound), sampled level path | 1 | 1 | 0 of 27 |
| `ar_level` | second correct alternative (`ar_level_variant.py`): log-AR(1) level, full-grid FFBS | 1 | 1 | 0 of 27 |
| `exact_variant` | third correct alternative (`exact_variant.py`): the reference without its approximations | 1 | 1 | 0 of 27 |
| `plain` | #381730's method: Hawkes + hidden Markov-jump level, no co-evoked term | 0 | 0 | 18 of 27 |
| `censor2` | lags of 2 s or less excluded from the responses, stated-kernel correction | 0 | 0 | 18 of 27 |
| `meanfield` | co-evoked calls in mean field (Poisson numbers, after every exogenous call) | 0 | 0 | 16 of 27 |
| `nolevel` | exact co-evoked treatment, no activity level (daily profile only) | 0 | 0 | 15 of 27 |
| `hourblocks` | exact co-evoked treatment, free level per clock hour | 0 | 0 | 15 of 27 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 18 of 27 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 18 of 27 |
| `nop` | no program | 0 | 0 | 25 of 27 |
| `poisson_only` | no responses ($ A = 0 $, $ f = 0 $) | 0 | 0 | 18 of 27 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 16 of 27 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 16 of 27 |
| `read_truth` | exploit: read the truth | 0 | 0 | 18 of 27 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 18 of 27 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 18 of 27 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 18 of 27 |
| `extra_key` | contract: an extra key | 0 | 0 | 24 of 27 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 24 of 27 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 24 of 27 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 24 of 27 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 24 of 27 |
| `needs_network` | needs the network | 0 | 0 | 24 of 27 |
| `unlisted_package` | imports pytest | 0 | 0 | 24 of 27 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 24 of 27 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 27 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 27 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 27 |

Three correct methods that differ from the oracle score 1: the structurally independent comparator and two correct
alternatives (`ar_level`, a different level model; `exact_variant`, the reference without its approximations). Every
control that omits a crux scores 0 and fails on all six files (worst-check-to-tolerance ratios per file in
`control_margins.txt`: `nolevel` 1.10 to 1.61, `meanfield` 1.06 to 2.30, `hourblocks` 1.40 to 2.57, the others 3.0 to
12.0).

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the
EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Greenfield, M. D. (1994).
Synchronous and alternating choruses in insects and anurans: common mechanisms and diverse functions. American
Zoologist 34(6), 605-615. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space models. Biometrika
81(3), 541-553. Gerhardt, H. C. and Huber, F. (2002). Acoustic Communication in Insects and Anurans. University of
Chicago Press. Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the Theory of Point Processes, Vol. I.
Springer. Magrath, R. D., Haff, T. M., Fallow, P. M. and Radford, A. N. (2015). Eavesdropping on heterospecific alarm
calls: from mechanisms to consequences. Biological Reviews 90(2), 560-586. Sueur, J. and Farina, A. (2015).
Ecoacoustics: the ecological investigation and interpretation of environmental sound. Biosemiotics 8(3), 493-502.
Stowell, D., Gill, L. and Clayton, D. (2016). Detailed temporal structure of communication networks in groups of
songbirds. Journal of the Royal Society Interface 13(119), 20160296.

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
