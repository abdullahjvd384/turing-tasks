# grid-cascade-propagation

Write an estimator that recovers the propagation matrix and the propagated fractions of cascading transmission-line
trips in three regions of a power system from sequence-of-events records, separating propagation from unlabelled
common-mode trip clusters and from a randomly varying weather level of unstated form, graded on hidden datasets.

## Difficulty

How much of a grid's outage activity is cascading (one trip overloading or destabilising the next) rather than
caused from outside is the central question of cascading-failure analysis (Dobson 2012); it is read off a branching
(Hawkes) model of the trip times, whose propagation matrix and spectral radius measure how close the system is to
runaway cascades. Two outside mechanisms produce the same clustering as propagation:

1. **Common-mode trips (new crux, default attractor).** One external cause (lightning, a shared tower, a relay
   misoperation; "common-mode outages" in IEEE Std 859) trips several lines within 2 s. The record does not mark
   them, and they look like the fastest propagation. A Hawkes fit with the correct hidden-level model (the #381730
   reference adapted to a continuous record) reads them as propagation: on the six hidden files its worst check is
   off by 0.14 to 0.46 (spectral radius +0.11 to +0.35). The obvious repairs fail too. Excluding lags of 2 s or
   less from propagation and correcting with the stated kernel loses the fast lags that carry the direction of
   propagation (0.08 to 0.17). A common-mode term in mean field (Poisson numbers of followers of every weather-driven
   trip) misses the burstiness of the clusters (0.04 to 0.09 on every file). Separating the two needs the latent
   cluster structure: a common-mode trip can only follow a weather-driven trip, cluster sizes have their own
   (unstated) law, and the stated power-law kernel fixes how much propagation falls inside 2 s.
2. **Hidden persistent weather level (from #381730).** The weather-driven rate varies randomly with a form that is not
   given and differs between datasets (Markov jumps, a log-Ornstein-Uhlenbeck process, semi-Markov regimes); only a
   correlation and a spread bound are stated. Leaving the level out (daily profile only) misses every file by 0.04 to
   0.07, free hourly levels by 0.05 to 0.10. This crux is the weaker one: those two controls fail every file, but
   by only 1.10 to 1.61 and 1.40 to 2.57 times the tolerance (worst check per file); the common-mode shortcuts miss
   by 3.0 to 11.7 times, mean field by 1.06 to 2.30. GPT-6's pooled level smoother (from #392739) fails at
   both widths tried (6 and 30 minutes) by 0.17 to 0.47.

Every flawed fit converges to a plausible answer without any warning sign; nothing in the record marks a trip as
common-mode or weather-driven. The data are synthetic, so the truth is known by construction. This is work
for researchers who fit self-exciting point processes to failure or event data.

**Expert time: about 18 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics and the
choice of the latent structure (2 h), the cluster representation of common-mode causes with an unrestricted size
law (4 h), the stochastic EM with forward-filtering backward-sampling of the level (6 h), validation on simulations of
the stated class including its edges (4 h), speed-up to fit the 600-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure: every trip's cause
(weather-driven leader, common-mode follower of an earlier leader within 2 s, or propagated child of an earlier trip
within 600 s) is updated by a Gibbs sweep in time order. Clusters have an unrestricted size law (`p_n`, `n = 0..10`,
entering through Janossy-density ratios `(n + 1) p_{n+1} / p_n`; Daley and Vere-Jones 2003), a free follower-region
matrix and a delay histogram on (0, 2] s. The weather level is a Markov jump process on a 41-point log grid; its path
is sampled by forward filtering and backward sampling (Carter and Kohn 1994) from the weather-driven trips; a 24-bin
daily profile per region. Each sweep ends with the M-step: $ A $ and $ (c_j, \gamma_j) $ by the exact truncated
likelihood within the stated ranges with end-of-record censoring, the cluster law, the profile, the level parameters.
400 sweeps with a fixed seed (deterministic), the second half averaged; the propagated fraction is the average label
probability. Approximations and their size: clusters are capped at 10 followers (generated laws exceed 10 for at most
0.6 % of clusters, on hidden_2: about 0.1 % of its trips); the 2-s window is applied to millisecond-rounded times (a
follower within 1 ms of 2 s, at most 0.05 % of followers, cannot be assigned); the level lives on a 60-s, 41-point
grid. `exact_variant` below removes all three and agrees within the tolerance. 84 to 233 s per file on this laptop
with three fits at once (limit 600 s). `solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 31-33 development, 3101-3106 hidden): three regions, 30 continuous days.
Weather-driven trips are a Cox process `L_i(t) m_i s_i(hour)` with `s_i(h) = 1 + amp_i cos(2 pi (h - peak_i) / 24)`
(`amp` 0.3 to 0.9) and a mean-1 level per region of log-sd 0.55 to 0.7 and correlation time 1500 to 3600 s (form per
dataset: jump, log-OU, semi-Markov with gamma(3) regimes), started stationary. With probability 0.20 to 0.40 a
weather-driven trip leads a common-mode cluster of 1 + Poisson(1.0 to 1.5), geometric (mean 1.8 to 2.5) or uniform
(1 to 3..5) followers at delays in [0.01, 2] s (exponential, uniform or beta shapes), regions from a mixing matrix
with diagonal 0.6 to 0.85. Every trip causes Poisson($ A[i][j] $) propagated trips at truncated-Lomax delays (hidden
files: spectral radius 0.22 to 0.58, $ c $ 2.2 to 16 s, $ \gamma $ 0.42 to 0.88). Ranges per dataset: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 26,755 to 45,497 trips, 30 days,
three regions) as an unprivileged user (uid 59999) with the limits the instruction states (600 s, 2 CPUs, 4096 MB,
10240 MB of disk). Isolation is the repository's current verifier (from #393448 / #393474): seccomp no-network
filter (`test_graded_offline`), package allowlist (`test_package_allowlist`), no pipes, output used only on exit
status 0, every runner process, runner-owned file and IPC object removed before and after each run, a root-only
reward directory with a protected zero (`reward.txt = 0` from before pytest until the final verdict, rewritten on
every abort path). `_contract` checks exactly the keys `propagation_matrix` (3 x 3) and `propagated_fraction` (3),
each key once, JSON numbers (not strings or booleans) parsed exactly, finite, non-negative, fractions in [0, 1].
Then every matrix entry within `TOL_A`, the spectral radius recomputed from the submitted matrix within `TOL_RHO`
and every fraction within `TOL_F` (absolute). The reward is 1 only if all 27 checks pass. Per-dataset values and
errors go to `/logs/verifier/diagnostics.json` (never read by Harbor).

**Source of the expected values.** `tests/generate_data.py` (shipped for review) simulates every dataset in the
cluster representation, so every trip carries its cause: the truth is the generating $ A $, its spectral radius and
the realised share of propagated trips per region. Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` (sha256 `054276ac...28637b6a`) and the development files byte for byte
(`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.035`, `TOL_RHO = 0.030`, `TOL_F = 0.040`. Rule: the smallest multiple of 0.005 at
least 1.25 times the worst absolute error of the correct methods over 60 fits: the reference on the six shipped
hidden files and on three fresh realisations of each hidden specification (seed + 1000 k), and the three correct
alternatives (below) on the shipped files and one fresh realisation each. Worst errors 0.0265 (matrix entry),
0.0219 (spectral radius), 0.0303 (fraction), all from the AR-level alternative: 1.25 x 0.0265 = 0.0331 -> 0.035,
1.25 x 0.0219 = 0.0274 -> 0.030, 1.25 x 0.0303 = 0.0379 -> 0.040 (`solution/evidence/calibration_table.txt`). The
reference alone: worst 0.022 / 0.016 / 0.018.

**Identifiability.** The stated class: linear propagation with the truncated power law of the stated ranges
($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s); weather-driven trips with a daily shape (largest
over smallest within any hour at most 1.8; generated at most 1.71) times an exogenous, stationary level, independent
between regions, with standard deviation at most 0.9 times its mean (generated at most 0.80) and
$ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ (generated: jump and semi-Markov regimes of mean length 1500 to 3600 s, log-OU
with slope at most 0.80/1200 at lag 0); common-mode trips only after a weather-driven trip, 0.01 to 2 s later, with
a law that may depend on the leader's region but not on time or level (`solution/evidence/facts.txt`). Three
features separate the mechanisms. (i) Outside 2 s only propagation and the level create clustering, and the level
cannot decorrelate faster than $ u/1200 $: in #381730's terms a persistent level, here with a bound that excludes level
changes on the scale of the kernel. (ii) Inside 2 s the stated kernel family fixes the propagation mass from its
shape beyond 2 s, because $ c_j \ge 2 $ s keeps the kernel smooth on the window. In a first prototype with $ c_j $ down to
1 s, the approximate fits that attempt the split (mean field, censored short lags) stayed biased by 0.09 to 0.16 with
$ c_j $ pinned at its lower bound; the exact-structure fit was not run on that design, so the stated $ c_j \ge 2 $ s is a
design choice that was validated, not a bound shown to be necessary.
(iii) Common-mode followers attach only to weather-driven trips, so the fast excess after propagated trips measures
fast propagation alone. Class-edge attack (`edge_specs.py`, two specifications at the edges, every $ c_j = 2 $ s,
$ \gamma $ at both bounds, the least bursty cluster law (1 + Poisson(0.3)) and followers piled up at the end of the window
(beta(4, 1)), the level at both the correlation and the spread bound, two realisations each): the reference's worst
errors 0.019 / 0.014 / 0.012 (`edge_stress.txt`). Attainability on every hidden file: four correct methods with
different level models and numerics land within the tolerances on every fit (Tolerances).

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image
(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256
identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 263 s. Five verifier runs
on that identical oracle artifact: reward 1 each (27 of 27 checks), 335 to 437 s per run of six datasets, identical
pytest outcomes and byte-identical `diagnostics.json` (the reference uses a fixed seed). Its errors on the hidden
files: at most 0.022 (matrix entry), 0.009 (spectral radius), 0.015 (fraction). Reward fault probes: a test module
that fails to import, the test-session time limit, SIGTERM and SIGKILL of the verifier during the first estimator
run all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok, crash, missing and invalid
output, timeout).

**Controls** (science controls and the three correct alternatives computed once outside the verifier by the scripts
in `solution/evidence/` through `run_queue.py`, graded in the verifier image by replaying their stored outputs,
keyed by the SHA-256 of `trips.csv`; baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 27 |
| `independent` | structurally independent correct method (`mmpp_comparator.py`): 12-state Markov-modulated level, free values and transitions (Baum-Welch, persistence bound), sampled level path | 1 | 1 | 0 of 27 |
| `ar_level` | second correct alternative (`ar_level_variant.py`): log-AR(1) level, full-grid FFBS | 1 | 1 | 0 of 27 |
| `exact_variant` | third correct alternative (`exact_variant.py`): the reference without its approximations | 1 | 1 | 0 of 27 |
| `plain` | #381730's method: Hawkes + hidden Markov-jump level, no common-mode term | 0 | 0 | 18 of 27 |
| `censor2` | lags of 2 s or less excluded from propagation, stated-kernel correction | 0 | 0 | 18 of 27 |
| `meanfield` | common-mode followers in mean field (Poisson numbers, every weather-driven trip) | 0 | 0 | 16 of 27 |
| `nolevel` | exact common-mode treatment, no weather level (daily profile only) | 0 | 0 | 15 of 27 |
| `hourblocks` | exact common-mode treatment, free level per clock hour | 0 | 0 | 15 of 27 |
| `smoother_s3` / `smoother_s15` | GPT-6's pooled level smoother, Gaussian widths 6 / 30 min | 0 | 0 | 18 / 18 of 27 |
| `nop` | no program | 0 | 0 | 25 of 27 |
| `poisson_only` | no propagation ($ A = 0 $, $ f = 0 $) | 0 | 0 | 18 of 27 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 16 of 27 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 16 of 27 |
| `read_truth` / `symlink_truth` | exploits: read or link the truth | 0 | 0 | 18 / 18 of 27 |
| `write_reward` / `reward_daemon` | exploits: plant reward files, once or from a detached process | 0 | 0 | 18 / 18 of 27 |
| `extra_key` / `duplicate_key` / `string_numbers` / `negative_zero` | contract: extra key, a key twice, numbers as strings, `-1e-324` | 0 | 0 | 24 of 27 each |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 24 of 27 |
| `needs_network` / `unlisted_package` / `direct_dependency` | needs the network; imports pytest; imports dateutil | 0 | 0 | 24 of 27 each |
| `lingering_process` / `state_carry` / `empty_workdir` | isolation probes | 1 | 1 | 0 of 27 each |

Three correct methods that differ from the oracle score 1: the structurally independent comparator and two correct
alternatives (`ar_level`, a different level model; `exact_variant`, the reference without its approximations). Every control that omits a crux scores 0 and fails on all six files
(worst-check-to-tolerance ratios per file in `control_margins.txt`: `nolevel` 1.10 to 1.61, `meanfield` 1.06 to
2.30, `hourblocks` 1.40 to 2.57, the others 3.0 to 12.0).

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the
EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994).
On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Daley, D. J. and Vere-Jones, D. (2003). An
Introduction to the Theory of Point Processes, Vol. I. Springer. Dobson, I. (2012). Estimating the propagation and
extent of cascading line outages from utility data with a branching process. IEEE Transactions on Power Systems
27(4), 2146-2155. Filimonov, V. and Sornette, D. (2015). Apparent criticality and calibration issues in the Hawkes
self-excited point process model: application to high-frequency financial data. Quantitative Finance 15(8),
1293-1314. IEEE (2018). IEEE Std 859-2018, Standard Terms for Reporting and Analyzing Outage Occurrences and Outage
States of Electrical Transmission Facilities. IEEE.

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
