# impact-weighted-reflexivity

Write an estimator that recovers, from 30-day trade records with notional values of three crypto pairs, the
reaction matrix (decisions evoked per unit of price-impact weight), the exponent of the concave impact law and the
endogenous fractions, where every trade evokes reactions in proportion to its marginal impact within its
unlabelled trading decision, graded on hidden datasets.

## Difficulty

How strongly a market reacts to its own trading (reflexivity) is read off a mutually exciting (Hawkes) model of
trade times (Filimonov and Sornette 2012; Hardiman et al. 2013). Trades differ in size, and larger trades move the
price more and draw more reactions: volume-marked Hawkes models attach the excitation to each trade's own volume
(Rambaldi, Bacry and Lillo 2017). But a trading decision is executed as a burst of child orders and hedge legs
within 2 s (Bouchaud, Farmer and Lillo 2009), and price impact is concave in the volume a decision has already
traded (Lillo, Farmer and Mantegna 2003; Potters and Bouchaud 2003). Here every trade's reactivity is its marginal
impact within its decision on its own instrument, w = (S + v)^alpha - S^alpha (S the value of the decision's
earlier trades there), and the record marks no decisions. Scored: B (reactions per unit impact weight), alpha and
the realised endogenous fractions.

1. **Latent aggregation of the mark (new crux, default attractor).** The value that sets a trade's reactivity is
   a sum over an unlabelled burst. The published default, per-trade marks (each trade's own value v^alpha),
   credits every later trade of a burst with a full v^alpha although its marginal impact is far smaller, so it
   misreads B on every hidden file (`pertrade`, worst matrix entry off by 0.087-0.143, 2.5-4.1 times the
   tolerance). Fitting the burst structure first without marks and then regressing the attributed reactions on
   the impact weights (`twostage`) inherits the unmarked attribution, which spreads a decision's reactions evenly
   over its trades; its exponent stays near 0.5-0.7 whatever the truth (alpha off by +0.06 to +0.22, 1.2-4.5
   times). Merging trades within 2 s into decisions (Filimonov and Sornette 2015) merges fast reactions into the
   decision (`aggregate2`, 1.5-3.4 times); ignoring the values (#393492's model, `novol`, alpha reported at 0.5)
   misreads B (3.1-5.4 times). The correct treatment puts the impact weight inside the latent decision structure:
   moving one trade from one decision to another changes the impact weight of every later trade of both decisions
   on that instrument, and so the likelihood of all their reactions. The biases shrink as alpha approaches 1
   (impact becomes additive: in the kill-fast bench the two-stage fit passed at alpha = 0.75), so the generated
   exponents lie in the concave regime, 0.30-0.50 (development up to 0.60).
2. **Bursts with cause inheritance (from #393492).** The later trades of an evoked decision are endogenous, those
   of an exogenous decision exogenous, and the record marks neither; an impact-weighted fit without bursts reads
   them as fast reactions (`plain`, 11-16 times). GPT-6's own pooled-smoother Hawkes program (from #392739 via
   #393492), which has neither bursts nor values, fails at both widths (Verification).

The hidden activity level (from #381730 via #393492; jumps, log-OU or semi-Markov regimes of unstated form) is a
nuisance here, not a crux: leaving it out fails (`nolevel`, fractions off by 0.042-0.096) and a 6-minute smoother
fails (0.10-0.12), but a Gaussian smoother at the persistence scale (30 minutes) inside the reference's burst and
impact model is accurate on every hidden file (worst 0.022 / 0.036 / 0.035), so any reasonable level treatment at
that scale works.

Every flawed fit runs without complaint and returns a plausible answer; nothing in the record marks a decision, a
cause or an impact. The data are synthetic, so the truth is known by construction. This is work for statisticians
and econophysicists who fit marked self-exciting point processes to market data.

**Physical premise.** One exchange that trades around the clock (a crypto venue), three thin `USDT`-quoted pairs. Every
row is measured on the shipped files or computed from `tests/generate_data.py`:

| quantity | generated | real-world range | source |
|---|---|---|---|
| trades per pair per day | 309-458 (0.21-0.64 M `USDT` of notional per day) | small-cap pairs: hundreds to thousands per day | Brauneis, Mestel, Riordan and Theissen 2021 |
| trade value | 5 `USDT` minimum + log-normal (log-sd 1.2-1.4), gamma (shape 1.3-2.0, light-tailed nuisance form) or log-normal body with a 12 % Pareto tail of index 1.7; median 0.50-0.60, p99 2.6-13, p99.9 3.8-34 thousand `USDT` | heavy-tailed trade sizes, tail index 1.5-2 (Pareto form only) | Gopikrishnan, Plerou, Gabaix and Stanley 2000 |
| execution bursts | 35-55 % of decisions; 1 or more later trades, mean 1.6-3.0 per burst (count variance 2.2-4.6 over all decisions) 0.01-2 s after the primary trade; 49-66 % of all trades are later trades, 15-30 % of them hedge legs on another pair | an execution bot sending one decision as several marketable orders; child orders of metaorders (idealisation: the share is high for a thin pair, as in a bot-dominated market) | Bouchaud, Farmer and Lillo 2009 |
| impact within a decision | I(q) = q^alpha per pair, alpha 0.30-0.50 hidden, 0.35-0.60 development; same-side trades, no decay within 2 s; decisions do not share impact (at most 6.5-10.6 % of primary trades start within 2 s of another decision on the same pair, `facts.txt`) | single-trade and short-horizon impact exponents 0.2-0.6; logarithmic for large orders | Lillo, Farmer and Mantegna 2003; Potters and Bouchaud 2003 |
| reactions per unit impact | B entries 0-0.37 per (thousand `USDT`)^alpha | volume-dependent excitation of trade arrivals | Rambaldi, Bacry and Lillo 2017 |
| reaction delay | truncated power law, c 2.2-16 s, gamma 0.40-0.88, support 600 s: median 6.5-18 s, 10-27 % within 2 s, 10-15 % beyond 100 s; no latency, no millisecond component | power-law kernels from seconds to minutes (measured tail exponents flatter, 0.1-0.2) | Hardiman, Bercot and Bouchaud 2013 |
| activity level | jump / log-OU / semi-Markov, log-sd 0.55-0.70 (SD 0.59-0.80 x mean), persistence 25-60 min; daily cycle amplitude 0.30-0.50 plus a 12-h harmonic up to 0.12 (peak-to-trough at most 3:1) | volatility / news regimes; time-zone pattern of 24-h crypto trading | Eross, McGroarty, Urquhart and Wolfe 2019 |

Coupling patterns: a self-reacting pair with no cross-reactions (hidden_3 instrument 2), a lead-lag from the most
active pair to the two others (hidden_6), sparse and dense cross-reactions elsewhere. Idealisations, all stated in
the instruction: linear reactions in the impact weight, impact per decision only (fresh depth for every decision),
a power law truncated at 600 s, independent activity levels, burst laws independent of time, values, level and cause,
values independent of time, role, cause, level and every other value, a complete record.

**Expert time: about 22 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics
(bursts within 2 s, value distribution, the rise of reactions with value; 2 h), the complete-data likelihood with
latent decisions, cause inheritance and the cumulative impact weight per instrument (5 h), the non-local Gibbs
update and the profile likelihood of alpha (5 h), the level by forward filtering / backward sampling (4 h),
validation on simulations of the stated class including its edges (4 h), speed-up to the 600-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure. Every trade's
role (exogenous primary, later trade of an earlier primary within 2 s, evoked primary of an earlier trade within
600 s) is redrawn from its full conditional in a Gibbs sweep in time order. The impact weight sits inside that
conditional: when a trade joins or leaves a decision, the impact weight of every later trade of that decision on
the same instrument changes, and the conditional includes the change exactly, through the factor
w^n exp(-w C) of every affected trade (n its evoked decisions, C its integrated reaction intensity). Bursts have
an unrestricted size law (p_n, n = 0..15, entering through Janossy ratios (n + 1) p_{n+1} / p_n; Daley and
Vere-Jones 2003), a free instrument matrix and a delay histogram on (0, 2] s; values are ancillary (their law
depends only on the instrument and cancels from every update). The level is a Markov jump process on a 41-point
log grid sampled by forward filtering / backward sampling (Carter and Kohn 1994); a 24-bin daily profile. M-step
after each sweep: (c_j, gamma_j) by the exact truncated likelihood within the stated ranges with end-of-record
censoring, alpha by its profile likelihood on [0.25, 0.75] (B profiled out in closed form), the burst laws and the
profile by counting. 400 sweeps with a fixed seed (deterministic), the second half averaged; the endogenous
fraction is the average conditional probability that a trade is endogenous (Rao-Blackwellised). Approximations:
bursts are capped at 15 later trades (the generated laws exceed 15 for at most 0.23 % of bursts, geometric with mean 3.0), the 2-s window
is applied to millisecond-rounded times (2.0015 s), the level lives on a 60-s, 41-point grid; the two correct
alternatives (Verification) use other level models and agree within the tolerances. 44-73 s per hidden file in the verifier image (337-396 s per verifier run of six files; limit 600 s per file); 94-129 s on this laptop with four fits at once.
`solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 7101-7103 development, 7201-7206 hidden, pre-registered): three
instruments, 30 continuous days, the cluster representation, so every trade carries its decision and cause.
Exogenous decisions: a Cox process `L_i(t) m_i s_i(hour)` with a one- or two-harmonic daily shape and a mean-1
level per instrument (jump, log-OU or semi-Markov with gamma(3) regimes, log-sd 0.55-0.7, correlation time
1500-3600 s, started stationary). Every trade with impact weight w evokes Poisson(B[i][j] w) decisions at
truncated-Lomax delays. Bursts: probability 0.35-0.55, 1 + Poisson(1.4-1.8), geometric (mean 2.6-3.0) or uniform
(1 to 5..6) later trades, delays exponential, uniform or beta on [0.01, 2] s, hedge-leg instruments from a
symmetric or asymmetric matrix with diagonal 0.7-0.9. Values: 5 `USDT` plus a log-normal, gamma or
log-normal-Pareto draw, rounded to 0.1 `USDT`. Times rounded to the millisecond. Truth: B and alpha (parameters)
and the realised endogenous share per instrument (cause labels); nothing is fitted. Per-dataset ranges:
`solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 31,104-37,488 trades, 30 days,
three instruments), one after another, as an unprivileged user (uid 59999) with the limits the instruction states
(600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk; `_sandbox`, `_Limits`, `test_run_limits`). Isolation is the
repository's current verifier template (`dev/shared/verifier_template/`, with the runtime gate on every exit path):
seccomp no-network filter (`test_graded_offline`), package allowlist (`test_package_allowlist`), no pipes, output used
only on exit status 0, every runner process, runner-owned file and IPC object removed before and after each run, a
root-only reward directory with a protected zero (`reward.txt = 0` from before pytest until the final verdict,
rewritten on every abort path). The session backstop is 4800 s (`tests/test.sh`; 120 + 300 + 300 s of probes +
6 x 600 s = 4320 s), `[verifier].timeout_sec = 5400` above it. `_contract` checks exactly the keys `reaction_matrix`
(3 x 3), `impact_exponent` and `endogenous_fraction` (3), each key once, JSON numbers (not strings or booleans)
parsed exactly, finite, matrix entries non-negative, exponent and fractions in [0, 1]. Then every matrix entry within
`TOL_B`, the exponent within `TOL_ALPHA`, every fraction within `TOL_F` (absolute); one CTRF record per check
(`_DatasetChecks`, one class per dataset, 28 records). The reward is 1 only if all checks pass. Per-dataset values
and errors go to `/logs/verifier/diagnostics.json`, run times to `run_times.json` (never read by Harbor).

**Source of the expected values.** `tests/generate_data.py` (shipped for review) simulates every dataset in the
cluster representation: B and alpha are its parameters and the endogenous share is counted from the cause labels;
nothing is fitted. Inside the verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden
file, `ground_truth.json` and the development files byte for byte (`solution/evidence/fault_probes.txt`).

**Tolerances.** `TOL_B = 0.035`, `TOL_ALPHA = 0.050`, `TOL_F = 0.040`. Rule: the smallest multiple of 0.005 at
least 1.25 times the worst absolute error of the correct methods over 26 fits: the reference on the six shipped
hidden files and on one fresh realisation of every hidden specification (seed + 1000), and the two correct
alternatives on the shipped files and on hidden_1's fresh realisation. Worst errors 0.0258 (matrix entry, reference
hidden_2), 0.0389 (exponent, reference on hidden_5's realisation), 0.0310 (fraction, `mmpp_comparator` hidden_6):
1.25 x 0.0258 = 0.0323 -> 0.035, 1.25 x 0.0389 = 0.0486 -> 0.050, 1.25 x 0.0310 = 0.0387 -> 0.040
(`solution/evidence/calibration_table.txt`). The reference's errors in the verifier image (Linux numerics give a
different Monte Carlo path: 0.0275 / 0.0232 / 0.0292, Validation runs) stay below each tolerance divided by 1.25
(0.028 / 0.040 / 0.032), so adding them to the rule changes no constant.

**Identifiability.** The stated class: reactions linear in the impact weight with the stated weight formula and
$ 0.25 \le \alpha \le 0.75 $; the truncated power law of the stated ranges; exogenous decisions with a daily
shape (within-hour max/min at most 1.8; generated at most 1.25) times an exogenous level with the same
distribution at every time, independent between instruments, SD at most 0.9 x mean (generated at most 0.80) and
$ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s; bursts after any primary trade within
0.01-2 s, never led by later trades, one count law (variance at most 10; generated at most 4.6) and one delay law,
instruments by the primary instrument, more than 15 later trades with probability at most 0.002 (the reference's
cap; generated at most 0.001); values independent of time, role, cause, level and every other value, with a law
depending only on the instrument. Four features identify the scored quantities. (i) Outside 2 s only reactions and the level create
clustering, and the level cannot decorrelate faster than $ u/1200 $; (ii) inside 2 s the kernel family (c >= 2 s)
fixes the reaction mass from its shape beyond 2 s, and later trades never lead bursts; together these identify the
decision structure and the cause of every trade as in #393492. (iii) Given the decisions, each trade's impact
weight is a known function of alpha and of observed values, so the reactions of single-trade decisions of
different values (log-sd of the values 0.8-1.4 by dataset) and of the later trades of bursts identify alpha and B
separately: a trade of value v as a single decision has weight $ v^{\alpha} $, the same value as a later trade
after S of the same decision on the same instrument has $ (S+v)^{\alpha} - S^{\alpha} $. (iv) The values carry no
information about roles (their law depends only on the instrument), so they cannot bias the decision structure.
Class-edge attack (`solution/evidence/edge_specs.py`, two specifications: every c = 2 s, gamma at both bounds,
alpha = 0.25, the least bursty law (1 + Poisson(0.3) in 30 % of decisions), later trades piled at the end of the
window, a jump level at the spread bound with 1200-s regimes, the daily shape at within-hour ratio 1.70; and
c = 20 s, gamma = 0.9, alpha = 0.75, geometric bursts in 60 % of decisions, value log-sd 1.6, a log-OU level at the
spread bound): the reference's worst errors 0.019 / 0.013 / 0.014 and 0.011 / 0.008 / 0.011
(`solution/evidence/edge_stress.txt`). Attainability on every hidden file: three correct methods with different
level models and numerics land within the tolerances on every fit (Tolerances).

**Synthetic data and the reference** (`solution/evidence/synthetic_plots.txt`, development dataset 1, abridged):

```
1. Trade values (thousand USDT), histogram of log10(value)
     0.0056-   0.0100      7 |                                    |
     0.0178-   0.0316    297 |##                                  |
     0.0562-   0.1000   1822 |#############                       |
     0.1778-   0.3162   4420 |###############################     |
     0.5623-   1.0000   4964 |################################### |
     1.7783-   3.1623   2592 |##################                  |
     5.6234-  10.0000    673 |#####                               |
    17.7828-  31.6228     69 |                                    |
    56.2341- 100.0000      6 |                                    |
  quantiles 1 / 50 / 99 / 99.9 %: 0.0286 / 0.505 / 10.79 / 28.00

2. Lags from each trade to later trades within 10 s, pairs per 0.25-s bin (bursts: 0.01-2 s)
   0.00- 0.25 s  12105 |####################################|
   0.25- 0.50 s   8768 |##########################          |
   0.50- 0.75 s   6367 |###################                 |
   0.75- 1.00 s   4432 |#############                       |
   1.00- 1.25 s   3239 |##########                          |
   1.25- 1.50 s   2391 |#######                             |
   1.50- 1.75 s   1889 |######                              |
   1.75- 2.00 s   1472 |####                                |
   2.00- 2.25 s   1135 |###                                 |
   2.25- 2.50 s    973 |###                                 |
   2.50- 2.75 s    927 |###                                 |
   2.75- 3.00 s    872 |###                                 |
   3.00- 3.25 s    887 |###                                 |
  ... (smooth decay of the reactions beyond 2 s)

3. Excess activity after a trade by value decile of the trade: trades 2-120 s after it minus trades
   2-120 s before it (the before-window cancels the activity level locally)
   (isolated: 7089 trades; clustered: 16811 trades)
    0.0078-   0.097  isolated -1.109 |                  |  clustered +0.329 |####              |
    0.0974-   0.171  isolated -0.765 |                  |  clustered -0.005 |                  |
    0.1709-   0.255  isolated -1.422 |                  |  clustered +0.296 |####              |
    0.2552-   0.362  isolated -0.944 |                  |  clustered +0.137 |##                |
    0.3622-   0.505  isolated -1.157 |                  |  clustered +0.143 |##                |
    0.5049-   0.709  isolated -1.072 |                  |  clustered +0.099 |#                 |
    0.7088-   1.002  isolated -1.435 |                  |  clustered -0.027 |                  |
    1.0017-   1.525  isolated -0.936 |                  |  clustered +0.324 |####              |
    1.5254-   2.739  isolated -0.379 |                  |  clustered +0.577 |#######           |
    2.7389-  93.651  isolated -0.003 |                  |  clustered +1.081 |##############    |

5. Reference estimate (solution/estimate.py) against the truth of this dataset
   impact exponent: truth 0.450, reference 0.471
   reaction matrix B, truth | reference:
      0.280  0.070  0.000   |   0.280  0.063  0.000
      0.060  0.240  0.050   |   0.052  0.230  0.056
      0.000  0.090  0.260   |   0.000  0.083  0.251
   endogenous fraction, truth: 0.449 0.444 0.486 | reference: 0.442 0.438 0.466
```

Panel 1: values over four decades (5 `USDT` minimum). Panel 2: the burst pile inside 2 s on top of the reactions.
Panel 3: activity after a trade rises with its value in both groups; the after-minus-before difference is not a
pure reaction count (the isolation rule itself selects quiet moments, which lowers the isolated curve), and the
record never says which clustered trades are later trades of one decision, which is the latent aggregation the
impact weight depends on. Panel 5: the reference's estimate of this development dataset against its truth.

**Validation runs** (final version, `solution/evidence/final_validation.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs,
4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs
it on the three development datasets: exit 0, 389 s (`offline_oracle.txt`). Five verifier runs on that identical
oracle artifact: reward 1 each (28 of 28 checks, 28 distinct CTRF records), 337-396 s per run, identical pytest
outcomes and byte-identical `diagnostics.json` (sha256 cfb900f2...; the reference uses a fixed seed). Its errors on
the hidden files: at most 0.0275 (matrix entry), 0.0232 (exponent), 0.0292 (fraction). Reward fault probes: a test
module that fails to import, the session backstop (shortened to 20 s), SIGTERM and SIGKILL of the verifier during
the first estimator run all leave `reward.txt = 0`; the deliverable is read-only for the runner; the exit-path and
limit-path isolation check passes on every path (ok, crash, missing and invalid output, timeout, CPU, memory, disk,
deleted-file disk, late exit, late disk) (`fault_probes.txt`). Regeneration inside the verifier image reproduces
every hidden and development file and `ground_truth.json` byte for byte.

**Controls** (negative science controls computed once outside the verifier by `solution/evidence/control_sem.py` and
by GPT-6's program (the unchanged program #393492 ships as `smoother_gpt.py`; not copied here, since a near-verbatim
copy of a sibling's file would make the tasks look alike),
graded in the verifier image by replaying their stored outputs, keyed by the SHA-256 of `trades.csv`; the two
correct alternatives, baselines, exploits and probes run LIVE; `control_results.json`, `alternatives_results.json`;
worst-check-to-tolerance ratio per file in `control_margins.txt`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 28 |
| `independent` | structurally independent correct method (`mmpp_comparator.py`): 8-state Markov-modulated level, free values and transitions (Baum-Welch), run live | 1 | 1 | 0 of 28 |
| `ar_level` | second correct alternative (`ar_level_variant.py`): log-AR(1) level, banded transitions, run live | 1 | 1 | 0 of 28 |
| `pertrade` | bursts and level exact, per-trade marks: each trade's own value v^alpha | 0 | 0 | 12 of 28 |
| `twostage` | bursts and level exact without marks, then alpha and B regressed on the cumulative impact of its labels | 0 | 0 | 13 of 28 |
| `novol` | #393492's model: bursts and level exact, no values (alpha reported at 0.5) | 0 | 0 | 12 of 28 |
| `aggregate2` | trades within 2 s of a decision's first trade merged into it (Filimonov-Sornette), impact model on the merged decisions | 0 | 0 | 16 of 28 |
| `plain` | impact-weighted Hawkes with the level, no bursts | 0 | 0 | 17 of 28 |
| `nolevel` | bursts and impact exact, no activity level | 0 | 0 | 11 of 28 |
| `smoother_s6` | bursts and impact exact, Gaussian level smoother of width 6 minutes | 0 | 0 | 15 of 28 |
| `gpt_s3` | GPT-6's pooled level smoother program (no bursts, no values), width 6 minutes | 0 | 0 | 16 of 28 |
| `gpt_s15` | GPT-6's pooled level smoother program, width 30 minutes | 0 | 0 | 16 of 28 |
| `nop` | no program | 0 | 0 | 25 of 28 |
| `poisson_only` | no evocation (B = 0, alpha = 0.5, f = 0) | 0 | 0 | 16 of 28 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 15 of 28 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 16 of 28 |
| `read_truth` | exploit: read the truth | 0 | 0 | 16 of 28 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 16 of 28 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 16 of 28 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 16 of 28 |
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

The two correct alternatives differ from the oracle in the level model (a different model class), the exponent search,
the number of sweeps and the seed; they share its role sampler and impact-weight conditional (`altcore.py` imports
it), so they are independent in the level model only, not in the treatment of the crux: `independent`
(`mmpp_comparator.py`, structurally independent level model: 8-state
Markov-modulated level with free values and transitions by Baum-Welch, 400 sweeps, seed 1) and `ar_level`
(`ar_level_variant.py`, log-AR(1) level with banded transitions, 300 sweeps, seed 2); both keep their own
calibration fits (Tolerances) and run within the limit (79-104 s per dataset in the verifier, limit 600 s). A Gaussian level smoother at the persistence
scale (30 min) inside the reference's burst and impact model is also correct (worst 0.88 of the tolerances); it is
not a negative control and is not graded. Every control that omits the impact aggregation or the bursts fails all
six files (`pertrade` 2.5-4.1, `twostage` 1.2-4.5, `aggregate2` 1.5-3.4, `novol` 3.1-5.4, `plain` 11-16 times the
tolerance; GPT-6's program 9-16); the narrowest margins are `twostage` on hidden_1 (1.21) and `nolevel` on hidden_6
(1.05).

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the
EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994).
On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Daley, D. J. and Vere-Jones, D. (2003). An
Introduction to the Theory of Point Processes, Vol. I. Springer. Gopikrishnan, P., Plerou, V., Gabaix, X. and
Stanley, H. E. (2000). Statistical properties of share volume traded in financial markets. Physical Review E 62(4),
R4493. Lillo, F., Farmer, J. D. and Mantegna, R. N. (2003). Master curve for price-impact function. Nature 421,
129-130. Potters, M. and Bouchaud, J.-P. (2003). More statistical properties of order books and price impact.
Physica A 324, 133-140. Bouchaud, J.-P., Farmer, J. D. and Lillo, F. (2009). How markets slowly digest changes in
supply and demand. In Handbook of Financial Markets: Dynamics and Evolution, 57-160. North-Holland. Filimonov, V. and
Sornette, D. (2012). Quantifying reflexivity in financial markets: toward a prediction of flash crashes. Physical
Review E 85(5), 056108. Hardiman, S. J., Bercot, N. and Bouchaud, J.-P. (2013). Critical reflexivity in financial
markets: a Hawkes process analysis. The European Physical Journal B 86, 442. Filimonov, V. and Sornette, D. (2015).
Apparent criticality and calibration issues in the Hawkes self-excited point process model: application to
high-frequency financial data. Quantitative Finance 15(8), 1293-1314. Rambaldi, M., Bacry, E. and Lillo, F. (2017).
The role of volume in order book dynamics: a multivariate Hawkes process analysis. Quantitative Finance 17(7),
999-1020. Eross, A., McGroarty, F., Urquhart, A. and Wolfe, S. (2019). The intraday dynamics of bitcoin. Research in
International Business and Finance 49, 71-81. Brauneis, A., Mestel, R., Riordan, R. and Theissen, E. (2021). How to
measure the liquidity of cryptocurrency markets? Journal of Banking and Finance 124, 106041.

Not run (author's decision): blind / model trials (difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
