# split-order-reflexivity

Write an estimator that recovers the trade-level branching matrix (reflexivity) and the endogenous fractions of three
instruments from 60-day trade records, separating evoked trading from unlabelled split orders (trading plans of
several decisions 30 to 300 s apart on one instrument, whose trades all inherit the plan's cause), from unlabelled
execution bursts after every decision, and from a randomly varying activity level of unstated form, graded on hidden
datasets.

## Difficulty

How much trading is a reaction to earlier trading (reflexivity) rather than driven by outside information is read off
a mutually exciting (Hawkes) model of trade times: the spectral radius of its branching matrix is the reflexivity index
and the endogenous share follows from it (Filimonov and Sornette 2012; Hardiman et al. 2013). Large orders are split
into child orders executed over minutes (metaorders; Lillo et al. 2005, Bouchaud et al. 2009), and Filimonov and
Sornette (2015) show how such structure inflates Hawkes estimates towards criticality. The task combines three latent
structures, nothing of which is marked in the record:

1. **Split orders with cause inheritance (new crux, default attractor + long diagnostic).** A trading plan places a
   sequence of decisions on one instrument, each 30 to 300 s after the previous one, with an unstated plan-length law
   (geometric, 1 + Poisson or uniform; mean 1.4 to 2.5 decisions) and an unstated gap law (gamma, uniform or
   log-normal). Every trade of a plan has the plan's cause: the continuation decisions of an exogenous plan are
   exogenous; those of an evoked plan are endogenous trades of the plan's parent. The continuations sit exactly at
   the evocation time scale, so no time window separates them (unlike the 2-s bursts of #393492): #393492's own
   reference reads them as same-instrument evocations (`v393492`: worst check per file 1.57 to 4.18 times the
   tolerance, on all six files). Plans scored without cause inheritance (`noinherit`, 6.4 to 10.8 times) and plans
   in mean field, a second same-instrument Hawkes kernel with inherited cause but without the at-most-one-continuation
   constraint (`meanfield`, fails 5 of 6 files, up to 3.4 times; passes hidden_6 at 0.76), fail too. Separating them needs the latent plan chain (at most one
   continuation per decision, the position of each decision in its plan, a free gap law) together with the stated
   fact that one power-law delay density serves every pair of instruments, so cross-instrument evocations and the
   delays below 30 s and above 300 s pin the evocation mass inside the plan window. The scored matrix is the
   trade-level one, `A = (I + M) E[K] B`: `B` decision-level plans per trade, `E[K]` decisions per plan, `M` the
   burst composition.
2. **Execution bursts with cause inheritance (from #393492).** A decision may be executed as several trades within
   2 s on any instrument; the later trades never start bursts and inherit the decision's cause. Without them
   (`plain`, 1.18 to 12.3 times) the fit fails.
3. **Hidden persistent activity level (from #381730 via #393534 and #393492).** The exogenous plan rate varies
   randomly with a form that is not given and differs between datasets (Markov jumps, a log-Ornstein-Uhlenbeck
   process, semi-Markov regimes); only a correlation and a spread bound are stated. Free hourly levels (`hourblocks`, 3.4 to 7.9 times) and GPT-6's
   pooled level smoother from #392739 (5.4 to 13.7 times at both widths) fail; leaving the level out (`nolevel`)
   fails 3 of 6 files (up to 1.95 times) and passes hidden_1, hidden_3 and hidden_5 (0.98, 0.81, 0.92). This crux
   is the weaker one, as in #393492.

Every flawed fit converges to a plausible answer without a warning sign. The data are synthetic, so the truth is known
by construction. This is work for statisticians and econophysicists who fit self-exciting point processes to market
data.

**Physical premise.** One exchange that trades around the clock (a crypto venue), three thinly traded instruments,
NTRADES trades in 60 days: 300 to 500 trades per instrument per day. A plan of 1 to 12 decisions spaced 30 s to 5 min
matches a TWAP-style execution algorithm slicing a parent order; bursts of 2 to 9 trades within 2 s match child orders
sweeping the book or the legs of a cross-instrument arbitrage; reaction delays of seconds to minutes (scale `c` 2.5 to
10 s, power-law tail) match the slow reactions of a thin market; an activity level that persists for 25 to 60
minutes with a daily cycle matches news- and volatility-driven regimes. Idealisations, all stated in the instruction:
the evocation delay is one power law truncated at 600 s for all pairs, every trade evokes plans by the same linear rule,
the instruments' activity levels are independent, the plan and burst laws do not depend on cause or time, and the
record is complete.

**Expert time: about 24 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics and the
choice of the latent structure (3 h), the plan chain with positions, exclusivity and censoring at the end of the
record, and the trade-level matrix `(I + M) E[K] B` (6 h), the burst representation and the level sampler (6 h),
validation on simulations of the stated class including its edges (6 h), speed-up to fit the per-run limit (3 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure: every trade's role
(exogenous plan start, later trade of an earlier primary trade within 2 s, evoked plan start from an earlier trade
within 600 s, or continuation of an earlier same-instrument primary trade 30 to 300 s before that has no continuation
yet) is updated by a Gibbs sweep in time order. A continuation option carries `r_p f(gap) / (1 - r_p F(time left))`
for the earlier decision at position `p` of its plan and the plan factors of the trade's own downstream chain at its
new positions (`r_p` continuation probability per position, shrunk towards the pooled rate; `f` a free 27-bin gap
histogram; end-of-record censoring through `F`). Bursts follow any primary trade with an unrestricted size law
(Janossy-density ratios `(n + 1) p_{n+1} / p_n`; Daley and Vere-Jones 2003), a free instrument matrix and a delay
histogram; the activity level is a Markov jump process on a 41-point log grid sampled by forward filtering and
backward sampling (Carter and Kohn 1994) from the exogenous plan starts; a 24-bin daily profile per instrument. Each
sweep ends with the M-step: `B` and the one delay density `(c, gamma)` by the exact truncated likelihood within the
stated ranges, pooled over all instrument pairs, then `r`, `f`, the burst law, the profile and the level
parameters. The reported matrix counts, per parent trade, every trade of every decision of the plans it evoked
(cause inheritance along plans and bursts), divided by the parents' exposure; the endogenous fraction is the share of
trades whose plan start is evoked. 400 sweeps with a fixed seed (deterministic), the second half averaged.
Approximations and their size: bursts capped at 15 later trades, plans at 12 decisions (the stated maximum), the
level on a 60-s, 41-point grid, the gap law as a 10-s histogram. 214 to 402 s per shipped hidden file on this laptop with five fits at once (212 to 402 s over all 15 reference fits); about 185 s per file in the verifier image (one verifier run of six files about 1135 s with two runs at once; limit 900 s per file). `solution/solve.sh` installs it
and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 51-53 development, 5101-5106 hidden): three instruments, 60
continuous days. Exogenous plans start as a Cox process `L_i(t) m_i s_i(hour)` with `s_i(h) = 1 + amp_i cos(2 pi
(h - peak_i) / 24)` (`amp` 0.3 to 0.9) and a mean-1 level per instrument of log-sd 0.55 to 0.7 and correlation time
1500 to 3600 s (form per dataset: jump, log-OU, semi-Markov with gamma(3) regimes), started stationary. Every trade
evokes Poisson(`B[i][j]`) plans at truncated-Lomax delays (one `(c, gamma)` per dataset: hidden `c` 2.5 to 10 s,
`gamma` 0.45 to 0.8; trade-level spectral radius 0.26 to 0.65). Plans: geometric (`q` 0.30, 0.45), 1 + Poisson
(0.6, 0.9) or uniform (1..3, 1..4) numbers of decisions (mean 1.43 to 2.5), gaps from a gamma, uniform or
log-normal law truncated to [30, 300] s; 16 to 37 % of the trades are primary trades of continuation decisions.
Every decision becomes a burst with probability 0.20 to 0.35: 1 + Poisson(1.5 to 2), geometric (mean 2.8 to 3.2) or
uniform (1 to 6..8) later trades at delays in [0.01, 2] s (exponential, uniform or beta shapes), instruments from a
mixing matrix with diagonal 0.6 to 0.85; 38 to 56 % of the trades are later trades of bursts. Truth:
`A = (I + M) E[K] B` with `M[i][k] = p E[n] mix[k][i]`, its spectral radius, the realised endogenous share. Times
are rounded to the millisecond. Ranges per dataset: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 64,779 to 86,826 trades, 60
days, three instruments), one after another, as an unprivileged user (uid 59999), and enforces every per-run
limit the instruction states, in `tests/test_state.py` itself and not only through the container's caps: 900 s
wall-clock (process group killed); 2 CPUs (`_sandbox` pins the program and all its children to two CPUs, and the
`_Limits` watchdog stops a run whose processes use more than 2 x 5 s + 0.5 s of CPU time in any 5-s window, which
catches a program that widens its own affinity); 4096 MB of memory (`_Limits` sums the proportional set size of all
runner processes every second; the program is also first in line for the kernel's out-of-memory killer); 10240 MB
of disk (a hard `RLIMIT_FSIZE` per file, and `_Limits` sums every byte the runner owns in its working directory and
every writable directory, plus deleted files it still holds open, every 2 s). A stopped run yields no output, so
its dataset fails `test_output_contract`; `test_run_limits` checks the pinning, the file cap and the OOM priority
with a probe launched exactly like the estimator. Isolation is the repository's current verifier
(`dev/shared/verifier_template`, from #393534 via #393492): seccomp no-network filter (`test_graded_offline`),
package allowlist (`test_package_allowlist`), no pipes, output used only on exit status 0, every runner process,
runner-owned file and IPC object removed before and after each run, a root-only reward directory with a protected
zero (`reward.txt = 0` from before pytest until the final verdict, rewritten on every abort path). The test session
has a backstop of 6600 s (`tests/test.sh`) that a program within the stated limits cannot reach (120 s network probe
+ 300 s package probe + 6 x 900 s = 5820 s plus cleanup), so the instruction states that no limit applies to the
combined time; `[verifier].timeout_sec = 7200` lies above it. `_contract` checks exactly the keys `branching_matrix`
(3 x 3) and `endogenous_fraction` (3), each key once, JSON numbers (not strings or booleans) parsed exactly, finite,
non-negative, fractions in [0, 1]. Then every matrix entry within `TOL_A`, the spectral radius recomputed from the
submitted matrix within `TOL_RHO` and every fraction within `TOL_F` (absolute). The reward is 1 only if all 28 checks
pass. Per-dataset values and errors go to `/logs/verifier/diagnostics.json` (never read by Harbor).

**Source of the expected values.** `tests/generate_data.py` (shipped for review) simulates every dataset in the
cluster representation, so every trade carries its plan, decision and cause: the truth is `A = (I + M) E[K] B` from
the generating parameters, its spectral radius and the realised share of endogenous trades per instrument. Nothing is
fitted. Inside the verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden file,
`ground_truth.json` and the development files byte for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.040`, `TOL_RHO = 0.030`, `TOL_F = 0.035`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over 24 fits: the reference on the six shipped hidden
files and on one fresh realisation of each hidden specification (seed + 1000), and the two correct alternatives
(below) on the shipped files. Worst errors 0.0290 (matrix entry, reference on a fresh hidden_5 realisation), 0.0227
(spectral radius, AR-level alternative on hidden_6), 0.0279 (fraction, comparator on hidden_2): 1.25 x 0.0290 =
0.03625 -> 0.040, 1.25 x 0.0227 = 0.02838 -> 0.030, 1.25 x 0.0279 = 0.03488 -> 0.035
(`solution/evidence/calibration_table.txt`). The reference alone: worst 0.029 / 0.021 / 0.021.

**Identifiability.** The stated class: linear evocation with ONE truncated power law for every pair of instruments
($ 2 \le c \le 20 $ s, $ 0.4 \le \gamma \le 0.9 $, zero beyond 600 s); plans of at most 12 decisions with a mean
of at most 3 (generated at most 2.5), one plan-length law for every instrument, gaps on [30, 300] s from one
distribution, independent of each other and of the number of decisions; bursts as in #393492 (later trades 0.01 to
2 s after the primary trade, never leading bursts, size variance at most 10, generated at most 7.04); exogenous
plan starts with a daily shape (largest over smallest within any hour at most 1.8; generated at most 1.71) times an
exogenous level with the same distribution at every time, independent between instruments, standard deviation at
most 0.9 times its mean (generated at most 0.80) and $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for
$ u \ge 30 $ s (as in #393492); nothing depends on time, level or cause (`solution/evidence/facts.txt`). Four
features separate the mechanisms. (i) Plans add no same-instrument pair below 30 s or above 300 s and no
cross-instrument pair at all, so the one parametric delay density is fixed by every cross-instrument evocation and
by the same-instrument delays outside the plan window, which fixes the evocation mass inside it; the continuations
are the rest. (ii) A decision has at most one continuation and a plan stays on one instrument, while evocations
are Poisson and cross instruments. (iii) Inside 2 s the bursts are separated as in #393492 ($ c \ge 2 $ s keeps the
kernel smooth there; later trades never lead bursts). (iv) The level cannot decorrelate faster than $ u/1200 $, so
it adds a nearly flat excess that the delays below 30 s see as well. The cause of every trade is then the cause
of its plan start, and $ A = (I + M) E[K] B $ follows by definition. Class-edge attack (`edge_specs.py`, two
specifications at the edges, two realisations each): `edge_a` piles the gaps at the lower end of the window
(log-normal, median 40 s), uses the slowest heavy-tailed kernel ($ c = 20 $ s, $ \gamma = 0.4 $: about half of
the evocation mass inside the plan window), no cross-instrument evocation at all, the least bursty decisions and
the level near the correlation and spread bounds; `edge_b` uses the longest plans allowed (geometric, mean 3), gaps
uniform over the whole window, the fastest kernel ($ c = 2 $ s, $ \gamma = 0.9 $) and bursty decisions. The
reference's worst errors there: 0.020 / 0.012 / 0.027 (`edge_stress.txt`), inside the tolerances. Attainability on
every hidden file: three correct methods with different level models and numerics land within the tolerances on
every fit (Tolerances).

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image
(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256
identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 1681 s while the laptop
ran eight other fits (the reason the per-run limit is 900 s). Five verifier runs on that identical oracle artifact:
reward 1 each (28 of 28 checks), 900 to 972 s per run of six datasets (two runs at once), identical pytest outcomes
and byte-identical `diagnostics.json` (the reference uses a fixed seed). Its errors on the hidden files: at most
0.024 (matrix entry), 0.019 (spectral radius), 0.019 (fraction). Reward fault probes: a test module that fails to
import, the test-session backstop (shortened to 20 s for the probe), SIGTERM and SIGKILL of the verifier during the
first estimator run all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok, crash,
missing and invalid output, timeout) and on the limit paths, run without a container CPU cap and with the memory
and disk limits lowered to 200 MB and 100 MB: a program that widens its affinity and keeps four processes busy, one
holding 300 MB, one storing 120 MB under `/tmp` and one holding 120 MB in deleted open files are each stopped with no
output, while four busy processes left on the pinned two CPUs pass. Regeneration inside the verifier image reproduces every hidden and
development file and `ground_truth.json` byte for byte.

**Controls** (science controls and the two correct alternatives computed once outside the verifier by the scripts
in `solution/evidence/` through `run_queue.py`, graded in the verifier image by replaying their stored outputs, keyed
by the SHA-256 of `trades.csv`; baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | ORACLE_REWARD | ORACLE_FAILED |
| `independent` | structurally independent correct method (`mmpp_comparator.py`): 12-state Markov-modulated level, free values and transitions (Baum-Welch, persistence bound), sampled level path | 1 | 1 | 0 of 28 |
| `ar_level` | second correct alternative (`ar_level_variant.py`): log-AR(1) level, full-grid FFBS | 1 | 1 | 0 of 28 |
| `v393492` | #393492's shipped reference: exact bursts and level, no plans (continuations read as evocations) | 0 | 0 | 16 of 28 |
| `noinherit` | plans modelled exactly, each continuation scored as evoked by the previous decision of its plan | 0 | 0 | 18 of 28 |
| `meanfield` | plans in mean field: Poissonized same-instrument continuation channel with inherited cause, no at-most-one-continuation constraint | 0 | 0 | 12 of 28 |
| `plain` | Hawkes + hidden Markov-jump level, no bursts and no plans | 0 | 0 | 14 of 28 |
| `nolevel` | the reference without an activity level (daily profile only) | 0 | 0 | 7 of 28 |
| `hourblocks` | the reference with a free level per clock hour | 0 | 0 | 18 of 28 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 18 of 28 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 18 of 28 |
| `nop` | no program | 0 | 0 | 25 of 28 |
| `poisson_only` | no evocation ($ A = 0 $, $ f = 0 $) | 0 | 0 | 18 of 28 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 18 of 28 |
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

Two correct methods that differ from the oracle score 1 (their run times, measured with five fits at once on this
laptop, were 395 to 906 s per file; they are graded by replay): the structurally independent comparator (a
different level model) and the AR-level alternative. Every control that omits the plans or their cause inheritance
scores 0 and fails on all six files (worst-check-to-tolerance ratios per file in `control_margins.txt`: `v393492`
1.57 to 4.18, `noinherit` 6.35 to 10.79, `plain` 1.18 to 12.27); `meanfield` fails 5 of 6 (hidden_4 by 1.01,
hidden_6 inside at 0.76). The level crux is weaker: `hourblocks` and both smoothers fail every file (3.4 to 13.7),
`nolevel` fails 3 of 6 (up to 1.95) and passes hidden_1, hidden_3 and hidden_5 (0.98, 0.81, 0.92), so a program
with the exact plan and burst structure and no level model scores 0, but through three files only.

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
1293-1314. Almgren, R. and Chriss, N. (2001). Optimal execution of portfolio transactions. Journal of Risk 3(2), 5-39.

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
