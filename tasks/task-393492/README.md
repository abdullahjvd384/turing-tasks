# trade-burst-reflexivity

Write an estimator that recovers the trade-level branching matrix (reflexivity) and the endogenous fractions of three
instruments from 30-day trade records, separating evoked trading from unlabelled execution bursts that follow every
decision and inherit its cause, and from a randomly varying activity level of unstated form, graded on hidden datasets.

## Difficulty

How much trading is a reaction to earlier trading (reflexivity) rather than driven by outside information is read off
a mutually exciting (Hawkes) model of trade times: the spectral radius of its branching matrix is the reflexivity index
and the endogenous share follows from it (Filimonov and Sornette 2012; Hardiman et al. 2013). Two features of real
order flow bias that reading, and Filimonov and Sornette (2015) show how both inflate estimates towards criticality:

1. **Execution bursts with cause inheritance (new crux, default attractor).** One trading decision is executed as
   several trades within 2 s (child orders, legs on other instruments; Lillo et al. 2005, Bouchaud et al. 2009). A
   burst follows exogenous AND evoked decisions, and its trades share the decision's cause: after an evoked decision
   they are endogenous trades of the decision's parent, after an exogenous one they are exogenous. The record marks
   neither. A Hawkes fit with the correct hidden-level model reads bursts as fast evocations (`plain`, worst check
   per file 2.6 to 8.5 times the tolerance). #393534's own reference, which allows such clusters only after exogenous events and counts
   them as exogenous, is wrong here: it calls the bursts of evoked decisions fast evocations of the primary trade
   and drops the evoked bursts from the parent (`v393534`, 1.3 to 5.7 times, spectral radius -0.05 to -0.23). The obvious repairs fail too: merging
   trades within 2 s into decisions as Filimonov and Sornette recommend and rescaling by the burst sizes merges fast
   evocations into bursts (`aggregate2`, 6.3 to 15.6 times: the decision-level fit plus burst rescaling overstates the spectral radius by 0.25 to 0.63); exact bursts scored as exogenous (`noinherit`, 1.06 to 5.1 times);
   bursts with a Poisson count (mean field, `meanfield`, 1.6 to 4.4 times). Separating them needs the latent decision
   structure: only primary trades lead bursts, the burst size law is unstated and very non-Poisson, the stated
   power-law kernel (`c >= 2` s) fixes how much evocation mass falls inside 2 s, and the scored matrix is the
   trade-level one, `A = (I + M) B`, with `M` the burst composition and `B` the decision-level matrix.
2. **Hidden persistent activity level (from #381730 via #393534).** The exogenous decision rate varies randomly with a
   form that is not given and differs between datasets (Markov jumps, a log-Ornstein-Uhlenbeck process, semi-Markov
   regimes); only a correlation and a spread bound are stated. Leaving it out (`nolevel`, fails 4 of 6 files, up to 1.9 times) or using free
   hourly levels (`hourblocks`, 1.4 to 3.5 times) fails; GPT-6's pooled level smoother (from #392739) fails at both widths
   tried (2.8 to 8.7 times). This crux is the weaker one (margins in Verification).

Every flawed fit converges to a plausible answer without any warning sign; nothing in the record marks a decision,
a burst or a cause. The data are synthetic, so the truth is known by construction. This is work for statisticians and
econophysicists who fit self-exciting point processes to market data.

**Physical premise.** One exchange that trades around the clock (a crypto venue), three thinly traded instruments,
28,093 to 42,965 trades in 30 days: 300 to 500 trades per instrument per day, one every three to five minutes on
average, the activity of a thin token pair rather than a major one. Bursts of mostly 2 to 9 trades within 2 s match an
execution algorithm's child orders or the legs of a cross-instrument (triangular) arbitrage; reaction delays of
seconds to minutes (scale `c` 2.2 to 16 s, power-law tail) match the slow reactions of a thin market (Hardiman et al.
2013 measured power-law kernels); an activity level that persists for 25 to 60 minutes with a daily cycle (amplitude
0.3 to 0.9) matches news- and volatility-driven regimes and the time-zone pattern of 24-hour markets. Idealisations,
all stated in the instruction: the evocation delay is a power law truncated at 600 s, every trade (whatever its
role) evokes decisions by the same linear rule, the instruments' activity levels are independent, the burst law does
not depend on the cause of the decision, and the record is complete.

**Expert time: about 20 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics and the
choice of the latent structure (2 h), the decision representation with bursts after every primary trade, an
unrestricted size law and cause inheritance, and the trade-level matrix `(I + M) B` (5 h), the stochastic EM with
forward-filtering backward-sampling of the level (6 h), validation on simulations of the stated class including its
edges (5 h), speed-up to fit the 600-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure: every trade's role
(exogenous primary trade, later trade of an earlier primary trade within 2 s, or evoked primary trade of an earlier
trade within 600 s) is updated by a Gibbs sweep in time order. Bursts follow any primary trade and have an
unrestricted size law (`p_n`, `n = 0..15`, entering through Janossy-density ratios `(n + 1) p_{n+1} / p_n`; Daley
and Vere-Jones 2003), a free instrument matrix and a delay histogram on (0, 2] s; later trades never lead bursts. The
activity level is a Markov jump process on a 41-point log grid sampled by forward filtering and backward sampling
(Carter and Kohn 1994) from the exogenous primary trades; a 24-bin daily profile per instrument. Each sweep ends with
the M-step: `B` and `(c_j, gamma_j)` by the exact truncated likelihood within the stated ranges with end-of-record
censoring, the burst law, the profile, the level parameters. The reported matrix counts, per parent trade, its
evoked primary trades and their later trades (cause inheritance), divided by the parents' exposure; the endogenous
fraction is the average probability that a trade belongs to an evoked decision. 400 sweeps with a fixed seed
(deterministic), the second half averaged. Approximations and their size: bursts are capped at 15 later trades
(generated laws exceed 15 for at most 0.36 % (hidden_5) of bursts); the 2-s window is applied to millisecond-rounded times; the level
lives on a 60-s, 41-point grid. `exact_variant` below removes all three and agrees within the tolerance. 114 to 160 s per shipped hidden file (70 to 179 s over all 24 reference fits) on this laptop with four fits at once; 61 to 108 s per file on average in the verifier image (364 to 645 s per verifier run of six files; limit 600 s per file).
`solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 41-43 development, 4101-4106 hidden): three instruments, 30
continuous days. Exogenous decisions are a Cox process `L_i(t) m_i s_i(hour)` with `s_i(h) = 1 + amp_i cos(2 pi (h -
peak_i) / 24)` (`amp` 0.3 to 0.9) and a mean-1 level per instrument of log-sd 0.55 to 0.7 and correlation time 1500
to 3600 s (form per dataset: jump, log-OU, semi-Markov with gamma(3) regimes), started stationary. Every trade evokes
Poisson(`B[i][j]`) decisions at truncated-Lomax delays (hidden: trade-level spectral radius 0.31 to 0.67, `c` 2.2 to
16 s, `gamma` 0.42 to 0.88). Every decision becomes a burst with probability 0.20 to 0.35: 1 + Poisson(1.5 to 2),
geometric (mean 2.8 to 3.2) or uniform (1 to 5..8) later trades at delays in [0.01, 2] s (exponential, uniform or beta
shapes), instruments from a mixing matrix with diagonal 0.6 to 0.85; 37 to 54 % of the trades are later trades of
bursts. Truth: `A = (I + M) B` with `M[i][k] = p E[n] mix[k][i]`, its spectral radius, the realised endogenous share.
Times are rounded to the millisecond. Ranges per dataset: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 28,093 to 42,965 trades, 30
days, three instruments), one after another, as an unprivileged user (uid 59999) with the limits the instruction
states (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk). Isolation is the repository's current verifier (from
#393448 / #393474 via #393534): seccomp no-network filter (`test_graded_offline`), package allowlist
(`test_package_allowlist`), no pipes, output used only on exit status 0, every runner process, runner-owned file and
IPC object removed before and after each run, a root-only reward directory with a protected zero (`reward.txt = 0`
from before pytest until the final verdict, rewritten on every abort path). The test session has a backstop of 4800 s
(`tests/test.sh`) that a program within the stated limits cannot reach (120 s network probe + 300 s package probe +
6 x 600 s = 4020 s plus cleanup), so the instruction states that no limit applies to the combined time;
`[verifier].timeout_sec = 5400` lies above it. `_contract` checks exactly the keys `branching_matrix` (3 x 3) and
`endogenous_fraction` (3), each key once, JSON numbers (not strings or booleans) parsed exactly, finite,
non-negative, fractions in [0, 1]. Then every matrix entry within `TOL_A`, the spectral radius recomputed from the
submitted matrix within `TOL_RHO` and every fraction within `TOL_F` (absolute). The reward is 1 only if all 27 checks
pass. Per-dataset values and errors go to `/logs/verifier/diagnostics.json` (never read by Harbor).

**Source of the expected values.** `tests/generate_data.py` (shipped for review) simulates every dataset in the
cluster representation, so every trade carries its decision and cause: the truth is `A = (I + M) B` from the
generating parameters, its spectral radius and the realised share of endogenous trades per instrument. Nothing is
fitted. Inside the verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden file,
`ground_truth.json` and the development files byte for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.050`, `TOL_RHO = 0.040`, `TOL_F = 0.050`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over 60 fits: the reference on the six shipped hidden
files and on three fresh realisations of each hidden specification (seed + 1000 k), and the three correct
alternatives (below) on the shipped files and one fresh realisation each. Worst errors 0.0389 (matrix entry), 0.0292
(spectral radius), 0.0378 (fraction), all from the AR-level alternative: 1.25 x 0.0389 = 0.0486 -> 0.050,
1.25 x 0.0292 = 0.0365 -> 0.040, 1.25 x 0.0378 = 0.0473 -> 0.050 (`solution/evidence/calibration_table.txt`). The
reference alone: worst 0.038 / 0.023 / 0.020.

**Identifiability.** The stated class: linear evocation with the truncated power law of the stated ranges
($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s); exogenous decisions with a daily shape
(largest over smallest within any hour at most 1.8; generated at most 1.71) times an exogenous level with the same distribution at every time,
independent between instruments and with the same law for all three, with standard deviation at most 0.9 times its mean (generated at most 0.80) and
$ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s (generated: jump and semi-Markov regimes of mean
length 1500 to 3600 s, which satisfy it for every $ u $; log-OU levels constant on a 10-s grid with slope at most
0.714/1200 at lag 0, which satisfy it from $ u = 25 $ s; `tests/generate_data.py`); bursts after any primary trade, later trades 0.01 to 2 s after
it on the true times, later trades never leading bursts, one burst-size law and one delay law for every primary
instrument, the later trades' instruments (independent of their delays) drawn from a distribution that may depend on
the primary trade's instrument, nothing depending on time, level or cause, with a burst-size variance of at most 10 (generated at most 7.0: geometric, mean 3.2),
so that rare huge bursts cannot carry an invisible share of `M` (`solution/evidence/facts.txt`). Four features separate the mechanisms. (i) Outside 2 s
only evocations and the level create clustering, and the level cannot decorrelate faster than $ u/1200 $. (ii) Inside
2 s the stated kernel family fixes the evocation mass from its shape beyond 2 s, because $ c_j \ge 2 $ s keeps the
kernel smooth on the window. (iii) Later trades of a burst never lead bursts, so the fast excess after them measures
fast evocations alone; the burst law is shared by exogenous and evoked decisions, so bursts after exogenous primary
trades (no evocation parent within 600 s) also fix it. (iv) The cause of a burst is the cause of its primary trade,
which (i) and (ii) identify; `A = (I + M) B` then follows by definition. Class-edge attack (`edge_specs.py`, two
specifications at the edges: every $ c_j = 2 $ s, $ \gamma $ at both bounds, the least bursty law (1 + Poisson(0.3)
in 60 % of decisions) and later trades piled up at the end of the window (beta(4, 1)), the level at both the
correlation and the spread bound, two realisations each): the reference's worst errors 0.033 / 0.024 / 0.012
(`edge_stress.txt`). Attainability on every hidden file: four correct methods with different level models and
numerics land within the tolerances on every fit (Tolerances).

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 361 s. Five verifier runs on that identical oracle artifact: reward 1 each (27 of 27 checks), 364 to 645 s per run of six datasets, identical pytest outcomes and byte-identical `diagnostics.json` (the reference uses a fixed seed). Its errors on the hidden files: at most 0.038 (matrix entry), 0.023 (spectral radius), 0.019 (fraction). Reward fault probes: a test module that fails to import, the test-session backstop (shortened to 20 s for the probe), SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok, crash, missing and invalid output, timeout). Regeneration inside the verifier image reproduces every hidden and development file and `ground_truth.json` byte for byte.

**Controls** (science controls and the three correct alternatives computed once outside the verifier by the scripts
in `solution/evidence/` through `run_queue.py`, graded in the verifier image by replaying their stored outputs, keyed
by the SHA-256 of `trades.csv`; baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 27 |
| `independent` | structurally independent correct method (`mmpp_comparator.py`): 12-state Markov-modulated level, free values and transitions (Baum-Welch, persistence bound), sampled level path | 1 | 1 | 0 of 27 |
| `ar_level` | second correct alternative (`ar_level_variant.py`): log-AR(1) level, full-grid FFBS | 1 | 1 | 0 of 27 |
| `exact_variant` | third correct alternative (`exact_variant.py`): the reference without its approximations | 1 | 1 | 0 of 27 |
| `plain` | Hawkes + hidden Markov-jump level, no bursts (every fast pair an evocation) | 0 | 0 | 18 of 27 |
| `v393534` | #393534's reference: bursts only after exogenous trades, burst trades exogenous | 0 | 0 | 18 of 27 |
| `meanfield` | bursts after every primary trade with cause inheritance, Poisson burst size (mean field) | 0 | 0 | 18 of 27 |
| `noinherit` | exact bursts after every primary trade, burst trades scored exogenous (no cause inheritance) | 0 | 0 | 15 of 27 |
| `aggregate2` | trades within 2 s merged into one decision (Filimonov-Sornette), Hawkes + level, A = (I + M) B | 0 | 0 | 14 of 27 |
| `nolevel` | exact burst treatment, no activity level (daily profile only) | 0 | 0 | 9 of 27 |
| `hourblocks` | exact burst treatment, free level per clock hour | 0 | 0 | 15 of 27 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 18 of 27 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 18 of 27 |
| `nop` | no program | 0 | 0 | 25 of 27 |
| `poisson_only` | no evocation ($ A = 0 $, $ f = 0 $) | 0 | 0 | 18 of 27 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 16 of 27 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 17 of 27 |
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

Three correct methods that differ from the oracle score 1 (their run times, measured with four fits at once on this
laptop, were 216 to 603 s per file; they are graded by replay): the structurally independent comparator and two correct
alternatives (`ar_level`, a different level model; `exact_variant`, the reference without its approximations). Every
control that omits the burst structure or its cause inheritance scores 0 and fails on all six files
(worst-check-to-tolerance ratios per file in `control_margins.txt`: `plain` 2.6 to 8.5, `v393534` 1.3 to 5.7,
`meanfield` 1.6 to 4.4, `noinherit` 1.06 to 5.1, `aggregate2` 6.3 to 15.6). The level crux is weaker: `hourblocks`
fails every file (1.4 to 3.5), `nolevel` fails 4 of 6 (up to 1.9) and passes hidden_1 and hidden_6 (0.88, 0.74), so a
program with the exact burst structure and no level model scores 0, but through four files only.

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the
EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994).
On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Daley, D. J. and Vere-Jones, D. (2003). An
Introduction to the Theory of Point Processes, Vol. I. Springer. Lillo, F., Mike, S. and Farmer, J. D. (2005). Theory
for long memory in supply and demand. Physical Review E 71(6), 066122. Bouchaud, J.-P., Farmer, J. D. and Lillo, F.
(2009). How markets slowly digest changes in supply and demand. In Handbook of Financial Markets: Dynamics and
Evolution, 57-160. North-Holland. Filimonov, V. and Sornette, D. (2012). Quantifying reflexivity in financial
markets: toward a prediction of flash crashes. Physical Review E 85(5), 056108. Hardiman, S. J., Bercot, N. and
Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process analysis. The European Physical
Journal B 86, 442. Filimonov, V. and Sornette, D. (2015). Apparent criticality and calibration issues in the Hawkes
self-excited point process model: application to high-frequency financial data. Quantitative Finance 15(8),
1293-1314. Bacry, E., Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes processes in finance. Market Microstructure and
Liquidity 1(1), 1550005.

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
