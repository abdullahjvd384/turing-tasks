# hot-potato-reflexivity

Write an estimator that recovers the decision-level branching matrix, the endogenous fractions and the reflexivity
index (the growth factor per generation of a trading cascade) of three instruments from 30-day trade records, in
which decisions are executed as unlabelled bursts whose trades inherit the decision's cause and whose burst
propensity is inherited from the evoking trade, with a randomly varying activity level of unstated form.

## Difficulty

How much trading is a reaction to earlier trading (reflexivity) is read off a mutually exciting (Hawkes) model of
trade times; the reflexivity index is its branching ratio, the expected growth per generation of a cascade
(Filimonov and Sornette 2012; Hardiman et al. 2013). Here three features stand between the record and that number:

1. **Inherited burst propensity (new crux, a conceptual trap).** A decision is executed as a burst (child orders,
   cross-instrument legs within 2 s) with probability `pi_0` if exogenous, `pi_H` if evoked by a trade of a burst
   and `pi_S` if evoked by a single-trade decision (`pi_S < pi_0 < pi_H`: algorithms answer algorithmic bursts with
   bursts, the "hot potato" trading of Kirilenko et al. 2017). The reflexivity index is then the Perron root of a
   6 x 6 next-generation matrix over (instrument, burst status), not the spectral radius of any 3 x 3 trade-level
   matrix: the trade-weighted trade-level matrix (#393492's target) averages bursty and calm lineages with the
   weights of the record and is low by 0.11 to 0.25 on the hidden files (exact, from the generating parameters).
   That reading fails even when every latent quantity is estimated correctly (`rho_trade`: the reference's own fit,
   1.95 to 3.70 times the tolerance on the six hidden files); #393492's reference, one burst probability for every decision, fails by 2.20 to 3.69 times; the 6 x 6 identity
   with one shared burst probability fails by 2.95 to 5.22 times. Nothing in a fitted model without inheritance looks wrong:
   it reproduces every rate and burst law of the record; only the co-occurrence of bursts along parent-child links,
   which the record does not mark, reveals it.
2. **Execution bursts with cause inheritance (from #393492).** Bursts follow exogenous and evoked decisions, their
   trades share the decision's cause, and the record marks neither. A Hawkes fit that reads bursts as fast
   evocations (`plain`) fails by 7.3 to 14.9 times the tolerance (B inflated by the bursts); aggregating trades within 2 s into decisions (Filimonov and Sornette 2015;
   `aggregate2`) by 2.2 to 4.6 times; burst trades scored exogenous (`noinherit`) by 3.1 to 6.1 times.
3. **Hidden persistent activity level (from #381730 via #393492).** The exogenous rate varies randomly with a form
   that differs between datasets; `nolevel` fails every file by 1.13 to 2.16 times, `hourblocks` by 1.45 to 2.54 times, GPT-6's pooled level smoother
   by 7.6 to 15.2 times at both widths tried. This crux is the weakest (margins in Verification).

**Physical premise.** One exchange trading around the clock, three thin instruments, 30,666 to 34,688 trades in 30
days (one every three to five minutes per instrument). Bursts of mostly 2 to 9 trades within 2 s are an algorithm's
child orders or the legs of a cross-instrument arbitrage; 40 to 61 % of the trades belong to bursts.
Reaction delays follow a power law truncated at 600 s (scale 2.2 to 16 s). Exogenous decisions are rarely bursts
(`pi_0` 0.06 to 0.15), decisions evoked by single trades even more rarely (`pi_S` 0.03 to 0.08), decisions evoked by
bursts usually (`pi_H` 0.72 to 0.85). Idealisations, all stated in the instruction: linear evocation identical for
every trade, independent instrument levels, burst laws that depend on nothing but the parent's burst status, a
complete record.

**Expert time: about 22 hours** for a statistician who already fits Hawkes processes by EM: diagnostics and the
choice of the latent structure (2 h), the decision representation with bursts, cause inheritance and inherited
propensity, including the non-local Gibbs update (6 h), the multitype growth factor (1 h), forward-filtering
backward-sampling of the level (6 h), validation on simulations of the stated class and its edges (5 h), speed-up to
the 600-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure: every trade's
role (exogenous primary trade, later trade of an earlier primary trade within 2 s, evoked primary trade of an
earlier trade within 600 s) is updated by a Gibbs sweep in time order. A decision's burst status enters through its
own probability given its parent (`1 - pi_a` for no later trade, `pi_a r_n` for `n`, with `r_n` free for
`n = 1..15`; Janossy-density ratios, Daley and Vere-Jones 2003) and through the statuses of the decisions its trades
evoked (`pi_s^{#burst} (1 - pi_s)^{#single}`): when a trade becomes the first later trade of a single-trade primary,
the weight carries the ratio of these products over that primary's evoked decisions (counts kept per trade). The
activity level is a Markov jump process on a 41-point log grid sampled by forward filtering and backward sampling
(Carter and Kohn 1994); a 24-bin daily profile per instrument. M-step each sweep: `B` and `(c_j, gamma_j)` by the
exact truncated likelihood within the stated ranges with end-of-record censoring, `pi_0, pi_S, pi_H`, `r`, the
later-trade instrument matrix `q`, a delay histogram, the profile, the level. Reported: `B`; `R` = spectral radius
of `K[(i,b),(j,s)] = pi_s [(I + E[n] q^T) B]_ij` (burst rows) and `(1 - pi_s) B_ij` (single rows), averaged over
the second half of 400 sweeps (fixed seed, deterministic); the endogenous fraction as the average probability that
a trade belongs to an evoked decision. Approximations: bursts capped at 15 later trades, the 2-s window applied to
millisecond-rounded times, the level on a 60-s, 41-point grid; `exact_variant` removes all three and agrees within
the tolerance. 108 to 152 s per shipped hidden file on this laptop with four fits at once; in the verifier image a whole session of six files took 365 to 528 s (about 60 to 90 s per file; limit 600 s per file). `solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 51-53 development, 4601-4606 hidden): three instruments, 30
continuous days. Exogenous decisions are a Cox process `L_i(t) m_i s_i(hour)` with `s_i(h) = 1 + amp_i cos(2 pi (h -
peak_i) / 24)` (`amp` 0.3 to 0.9) and a mean-1 level per instrument of log-sd 0.55 to 0.7 and correlation time 1500
to 3600 s (form per dataset: Markov jump, log-Ornstein-Uhlenbeck, semi-Markov with gamma(3) regimes), started
stationary. Every trade evokes Poisson(`B[i][j]`) decisions at truncated-Lomax delays (`c` 2.2 to 16 s, `gamma`
0.4 to 0.88; hidden `R` 0.47 to 0.72). A decision is a burst with probability `pi_0`, `pi_S` or `pi_H` (above),
with 1 + Poisson(1.5 to 2), geometric (mean 2.8 to 3.2) or uniform (1 to 6..8) later trades at delays in [0.01, 2] s
(exponential, uniform or beta shapes), instruments from a mixing matrix with diagonal 0.6 to 0.85. Instrument 2 of
hidden_3 has no cross-instrument entries in `B`; it is coupled to instruments 0 and 1 only through cross-instrument burst trades.
Truth: `B`, `R` = spectral radius of `K` from the generating parameters, the realised endogenous share. Times are
rounded to the millisecond. Ranges per dataset: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the limits the instruction states (600 s per run, 2 CPUs, 4096 MB, 10240 MB of
disk), enforced in `tests/` (`_sandbox`, `_Limits`, `test_run_limits`). Isolation is the repository's current
verifier (via #381774): seccomp no-network filter (`test_graded_offline`), package allowlist
(`test_package_allowlist`), no pipes, output used only on exit status 0, every runner process, file and IPC object
removed before and after each run, a root-only reward directory with a protected zero. `_contract` checks exactly
the keys `decision_matrix` (3 x 3), `reflexivity_index` (one number) and `endogenous_fraction` (3), each key once,
JSON numbers parsed exactly, finite, non-negative, fractions in [0, 1]. Then every matrix entry within `TOL_B`, the
index within `TOL_R` and every fraction within `TOL_F` (absolute): 13 accuracy checks per file, reward 1 only if
every check of every file passes. Per-dataset errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in the cluster representation, so every trade
carries its decision, burst status and cause: `B` is a generating parameter, `R` the spectral radius of `K` built
from the generating parameters (`next_generation`; `E[Z_g] = 1^T K^g v`, so the limit in the instruction is this
radius), the fractions are realised shares. Nothing is fitted. Inside the verifier image `python3
/tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development files
byte for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_B = 0.030`, `TOL_R = 0.065`, `TOL_F = 0.045`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over 66 fits: the reference on the six shipped
hidden files (on this laptop and in the verifier image) and on three fresh realisations of each hidden
specification (seed + 1000 k), and the three correct alternatives on the shipped files and one fresh realisation
each. Worst errors 0.0237 (matrix entry, `ar_level`), 0.0484 (reflexivity index, `exact_variant` on a fresh realisation of hidden_2, where all four methods read +0.04 to +0.05: that realisation's data point to a larger R), 0.0331 (fraction, `ar_level`): 1.25 x 0.0237 = 0.0296 -> 0.030, 1.25 x 0.0484 = 0.0605 -> 0.065, 1.25 x 0.0331 = 0.0414 -> 0.045. The reference alone: worst 0.013 / 0.038 / 0.025 over its 24 fits, 0.011 / 0.011 / 0.011 on the shipped files (`solution/evidence/calibration_table.txt`).

**Identifiability.** The stated class: linear evocation with the truncated power law of the stated ranges ($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s), identical for every trade; exogenous decisions with a daily shape (largest over smallest within any hour at most 1.8; generated at most 1.703) times an exogenous level with the same distribution at every time, independent between instruments with one law, standard deviation at most 0.9 times its mean (generated at most 0.80) and $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s (jump and semi-Markov regimes of mean length 1500 to 3600 s satisfy it for every $ u $; log-OU levels, constant on a 10-s grid, from $ u = 25 $ s); a burst with probability $ \pi_0 $, $ \pi_S $ or $ \pi_H $ according to the parent's burst status only ($ \pi_S < \pi_0 < \pi_H $), later trades 0.01 to 2 s after the primary trade, never leading bursts, one size law (variance at most 10; generated at most 7.04, so rare huge bursts cannot carry an invisible share of the trades) and one delay law for every decision, instruments independent of delays. Five features separate the mechanisms. (i) Outside 2 s only evocations and the level cluster trades, and the level cannot decorrelate faster than $ u/1200 $. (ii) Inside 2 s the stated kernel family fixes the evocation mass from its shape beyond 2 s ($ c_j \ge 2 $ s keeps it smooth on the window). (iii) Later trades never lead bursts and every burst shares one size, instrument and delay law, so all bursts, exogenous or evoked, fix those laws. (iv) Given the parent of each decision ((i), (ii)) and the burst status of both (its own later trades), $ \pi_a $ is the burst share of the decisions whose parent has status $ a $: thousands of decisions per class on every file. (v) $ R $ is then the spectral radius of $ K $ by the multitype branching identity (Harris 1963), and $ B $ and the fractions follow by counting. Class-edge attack (`edge_specs.py`, two specifications, two realisations each: every $ c_j = 2 $ s, $ \gamma $ at both bounds, uniform and end-loaded (beta(4, 1)) burst delays, the least bursty law with the sharpest inheritance and exogenous bursts rare ($ \pi $ = 0.03 / 0.02 / 0.90), the size variance at the bound (9.99) with weak inheritance (0.20 / 0.15 / 0.50), the level at the correlation and spread bounds): the reference's worst errors 0.017 / 0.042 / 0.018 (`edge_stress.txt`). Attainability on every hidden file: four correct methods with different level models, numerics and estimators of $ R $ (counted versus assembled next-generation matrix) land within the tolerances on every fit.

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 293 s. Five verifier runs on that identical oracle artifact: reward 1 each (28 of 28 checks), 365 to 528 s per run of six datasets, identical pytest outcomes and byte-identical `diagnostics.json` (fixed seed). Its errors on the hidden files: at most 0.011 (matrix entry), 0.012 (reflexivity index), 0.010 (fraction). Reward fault probes: a test module that fails to import, the test-session backstop (shortened to 20 s), SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok, crash, missing and invalid output, timeout, CPU, memory and disk limits). Regeneration inside the verifier image reproduces every hidden and development file and `ground_truth.json` byte for byte.

**Controls** (science controls and correct alternatives computed once outside the verifier by the scripts in
`solution/evidence/`, graded in the verifier image by replaying their stored outputs, keyed by the SHA-256 of
`trades.csv`; baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 28 |
| `independent` | comparator (`mmpp_comparator.py`): 12-state Markov-modulated level by Baum-Welch, reflexivity from the next-generation matrix counted on the sampled cascades, 800 sweeps | 1 | 1 | 0 of 28 |
| `ar_level` | second correct alternative (`ar_level_variant.py`): log-AR(1) level, full-grid FFBS | 1 | 1 | 0 of 28 |
| `exact_variant` | third correct alternative (`exact_variant.py`): the reference without its approximations | 1 | 1 | 0 of 28 |
| `rho_trade` | the reference's own fit, reflexivity read as #393492's: spectral radius of the trade-weighted 3 x 3 trade-level matrix | 0 | 0 | 6 of 28 |
| `v393492` | #393492's reference unchanged: one burst probability for every decision, reflexivity = spectral radius of its trade-level matrix | 0 | 0 | 9 of 28 |
| `shared` | the reference's model and 6 x 6 identity with one burst probability (burst propensity not inherited) | 0 | 0 | 10 of 28 |
| `plain` | Hawkes + hidden level, no bursts (every fast pair an evocation) | 0 | 0 | 13 of 28 |
| `noinherit` | #393492's exact bursts, burst trades scored exogenous (no cause inheritance) | 0 | 0 | 15 of 28 |
| `aggregate2` | trades within 2 s merged into one decision (Filimonov-Sornette), Hawkes + level, R from (I + M) B | 0 | 0 | 15 of 28 |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 13 of 28 |
| `hourblocks` | free level per clock hour, rest exact | 0 | 0 | 15 of 28 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 13 of 28 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 14 of 28 |
| `nop` | no program | 0 | 0 | 25 of 28 |
| `poisson_only` | no evocation ($ B = 0 $, $ R = 0 $, $ f = 0 $) | 0 | 0 | 18 of 28 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 15 of 28 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 17 of 28 |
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

Three correct methods that differ from the oracle score 1 (graded by replay; 250 to 365 s per file for the comparator with four fits at once on this laptop): the structurally independent comparator (different level model and a counted, not assembled, next-generation matrix) and two correct alternatives. Every control that omits a crux scores 0 and fails on all six files (worst check / tolerance per file, `control_margins.txt`): `rho_trade` 1.95 to 3.70 (it fails exactly the six reflexivity checks: the new trap in isolation), `v393492` 2.20 to 3.69, `shared` 2.95 to 5.22, `plain` 7.3 to 14.9, `noinherit` 3.1 to 6.1, `aggregate2` 2.2 to 4.6, `hourblocks` 1.45 to 2.54, the smoothers 7.6 to 15.2. The level crux is the weakest: `nolevel` fails every file, by only 1.13 on hidden_1.

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Harris, T. E. (1963). The Theory of Branching Processes. Springer. Celeux, G. and Diebolt, J. (1985).
The SEM algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the mixture problem.
Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space
models. Biometrika 81(3), 541-553. Diekmann, O., Heesterbeek, J. A. P. and Metz, J. A. J. (1990). On the definition
and the computation of the basic reproduction ratio R0 in models for infectious diseases in heterogeneous
populations. Journal of Mathematical Biology 28, 365-382. Daley, D. J. and Vere-Jones, D. (2003). An Introduction to
the Theory of Point Processes, Vol. I. Springer. Filimonov, V. and Sornette, D. (2012). Quantifying reflexivity in
financial markets: toward a prediction of flash crashes. Physical Review E 85(5), 056108. Hardiman, S. J., Bercot,
N. and Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process analysis. The European
Physical Journal B 86, 442. Filimonov, V. and Sornette, D. (2015). Apparent criticality and calibration issues in
the Hawkes self-excited point process model: application to high-frequency financial data. Quantitative Finance
15(8), 1293-1314. Kirilenko, A., Kyle, A. S., Samadi, M. and Tuzun, T. (2017). The Flash Crash: high-frequency
trading in an electronic market. The Journal of Finance 72(3), 967-998.

Not run (author's decision): blind / model trials (difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
