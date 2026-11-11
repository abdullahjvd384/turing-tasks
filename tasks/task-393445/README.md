# hedge-burst-reflexivity

Write an estimator that recovers the trade-level branching matrix (reflexivity), the endogenous fractions and the
fast-reaction share of three instruments from 28-day trade records in which latency-bound fast reactions (hedges,
20 to 500 ms) fall inside the window of unlabelled execution bursts (legs within 2 s that inherit their decision's
cause), on top of power-law reactions and a randomly varying activity level of unstated form; graded on hidden datasets.

## Difficulty

Reflexivity, the share of trading that reacts to earlier trading, is read off a mutually exciting (Hawkes) model of
trade times: the spectral radius of its branching matrix and the endogenous share (Filimonov and Sornette 2012;
Hardiman et al. 2013). Execution bursts (one decision executed as several trades within 2 s) inflate it unless the
latent decisions are reconstructed (Filimonov and Sornette 2015); #393492 built that crux with a reaction kernel whose
scale is at least 2 s, so evocation was smooth on the burst window and the window's excess was all bursts. Real
venues break that idealisation: market makers hedge a fill on a related instrument within tens to hundreds of
milliseconds (Budish et al. 2015; Dobrev and Schaumburg 2017).

1. **Fast hedges inside the burst window (new crux, default attractor and long diagnostic).** Every trade, whatever
   its role, evokes fast decisions 20 to 500 ms later (one delay law of unstated form) besides power-law reactions.
   A fast reaction is a new, endogenous decision (it can be a burst and evokes in turn); a leg belongs to its
   decision and inherits its cause. After a primary trade both fall on the same lags and instruments. They separate
   only through the role asymmetry the instruction states: a leg of a burst evokes fast reactions exactly like a
   primary trade but never has legs of its own, and legs need a primary trade within 2 s. Reading every fast trade
   after a primary as a leg (#393492's own reference, `v393492`: hedges of exogenous trades become exogenous legs)
   fails every file (worst check 4.3 to 10.4 times its bound; 1.9 to 5.8 without the fast share it does not
   report); a flexible kernel without bursts (`nolegs`) 3.8 to 8.1; letting legs lead legs (`noasym`, no asymmetry)
   1.3 to 5.1; letting only primary trades evoke fast reactions (`legnofast`) 3.7 to 9.0; merging trades within 2 s
   (Filimonov-Sornette aggregation, `aggregate2`) 4.3 to 10.4; `noasym` and `legnofast` together, whose radius
   biases have opposite signs, 2.5 to 8.0.
2. **Execution bursts with cause inheritance (from #393492).** Exact bursts but legs of evoked decisions scored
   exogenous (`noinherit`) 9.6 to 13.2; the power-law channel alone with bursts (`nofast`) 4.3 to 10.4 (2.1 to 5.6
   without the fast share).
3. **Hidden persistent activity level (from #381730 via #393492).** No level (`nolevel`) fails four of the six files, by up
   to 1.8 times a bound; GPT-6's pooled level smoother (no bursts, no fast channel) at two widths 6.0 to 10.4. The
   weakest crux, and only the existence of the level matters: free hourly levels (`hourblocks`, rest exact) pass
   every file on this laptop (worst 0.77 of a bound), so the form of the level model is not a crux.

Ranges are the worst check divided by its bound, per hidden file, over the six files (all fail unless
stated; `solution/evidence/calibration_table.txt`). Every flawed fit converges to a plausible answer; nothing in the record marks a decision, a leg, a hedge or a cause,
and an agent that simulates its own (wrong) structure confirms it. The data are synthetic, so the truth is known by
construction. This is work for statisticians and econophysicists who fit self-exciting point processes to market data.

**Physical premise** (`solution/evidence/premise_table.txt`, reviewed against check 10 before any data were generated):

| quantity | generated | real-world | source |
|---|---|---|---|
| record, resolution | 28 days, ms, around the clock, no weekly cycle (idealisation) | crypto venues trade 24/7; weekend activity somewhat lower | Eross et al. 2019 |
| trades per instrument per day | 375-525 (31.5-44.0k trades / 3 / 28 days; one per 2.7-3.8 min) | small-cap pairs: hundreds to thousands of trades per day | Brauneis, Mestel, Riordan and Theissen 2021 (J. Banking Finance 124, 106041) |
| exogenous decisions per instrument per day | 69-130 | (follows from the two rows around it) | - |
| daily shape (two harmonics) | first 0.20-0.40, second 0.05-0.10; peaks 13-17 h; full-day peak/trough 1.9-2.6; within any hour <= 1.19 | bitcoin intraday activity: peak/trough about 2-3, peaks in European/US hours | Eross, McGroarty, Urquhart and Wolfe 2019 (Res. Int. Bus. Finance 49, 71-81) |
| activity level | CV 0.59-0.80, regimes / correlation time 25-60 min, three instruments independent (a common factor would mimic cross-excitation; stated idealisation) | news-driven activity surges lasting tens of minutes | Rambaldi, Pennesi and Lillo 2015 (Phys. Rev. E 91, 012819) |
| execution bursts | 20-33 % of decisions; legs n >= 1, mean 2.5-4.5, variance <= 6, P(n > 8) <= 3.9 %; 17-40 % of legs on another instrument; leg delays 10 ms-2 s (truncated exponential scale 0.3-0.6 s, beta, uniform) | "strategic runs": linked order messages of one trader at millisecond intervals | Hasbrouck and Saar 2013 (J. Financial Markets 16, 646-679) |
| power-law reactions | shifted truncated Lomax on [0.02, 600] s, scale 2.2-16 s, exponent 0.42-0.88; 2.7-9.2 % of these reactions within 0.5 s, 10-27 % within 2 s | power-law Hawkes kernels from milliseconds to minutes in trade data (measured exponent ~0.15 on E-mini; lighter tails here: an idealisation of a thin market) | Hardiman, Bercot and Bouchaud 2013 (Eur. Phys. J. B 86, 442); Bacry, Mastromatteo and Muzy 2015 (Market Microstructure and Liquidity 1, 1550005) |
| fast reaction latency | 20-500 ms, medians 40-250 ms (log-normal, uniform, gamma, two-peak = colocated / remote mix) | automated cross-market reactions at technologically determined millisecond lags; public crypto API round trips from about 6 ms to over 1 s depending on location | Dobrev and Schaumburg 2017 (Federal Reserve working paper, high-frequency cross-market trading); Budish, Cramton and Shim 2015 (Q. J. Econ. 130, 1547-1621); CCXT latency measurement ("How far is your exchange?", docs.ccxt.com) |
| fast reactions per trade | 0.10-0.25 (sum over instruments; per pair <= 0.11; 30-73 % of all evoked decisions); same-instrument entries 0-0.05 (quote matching) | market makers hedge fills at once on correlated instruments (ES-SPY arbitrage) | Budish et al. 2015; Baron, Brogaard, Hagstromer and Kirilenko 2019 (J. Financial Quant. Anal. 54, 993-1024) |
| structure of B | mostly diagonal-dominant; hidden_6 a one-way lead-lag cycle on top of a 0.09 diagonal; hidden_2 no same-instrument fast reactions; hidden_3 instrument 2 no power-law cross reactions | lead-lag between related assets | Huth and Abergel 2014 (J. Empirical Finance 26, 41-58) |
| trade-level reflexivity rho(A) | 0.56-0.72 | Hawkes branching ratios about 0.6-0.9 in trade data | Filimonov and Sornette 2012 (Phys. Rev. E 85, 056108); Hardiman et al. 2013 |

Idealisations, all stated in the instruction: linear evocation identical for every trade (a market maker hedges
each fill separately), one fast-delay law for every pair, no trade side or size, independent levels (a common factor
would mimic cross-excitation), no weekly cycle, burst laws independent of time, level and cause, a complete record.

**Expert time: about 22 hours** for a statistician who already fits Hawkes processes by EM: diagnostics of the
sub-second structure and the choice of the latent roles (3 h), the four-role decision representation with cause
inheritance, the leg/hedge asymmetry and the Janossy burst terms (6 h), forward-filtering backward-sampling of the
level (5 h), validation on simulations of the stated class including its edges (6 h), speed-up to the 600-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure. Each trade has one
of four roles: exogenous primary trade; leg of an earlier primary trade at most 2 s before it; primary trade evoked
by an earlier trade through the power-law channel (shifted truncated Lomax on [0.02, 600] s, exact likelihood with
end-of-record censoring, c and gamma within the stated ranges); primary trade evoked through the fast channel (delay
law a 12-bin histogram on [0.02, 0.5] s, one for every pair). Roles and parents are updated by a Gibbs sweep in time
order; legs follow primary trades only; a free leg-count law (`p_n`, n <= 15, Janossy ratios `(n + 1) p_{n+1} / p_n`;
Daley and Vere-Jones 2003), a free leg-instrument matrix and a 40-bin leg-delay histogram. The activity level is a
Markov jump process on a 41-point log grid sampled by forward filtering and backward sampling (Carter and Kohn 1994);
a 24-bin daily profile. Reported, averaged over the second half of 400 sweeps (fixed seed, deterministic): the
trade-level matrix (evoked primary trades plus the legs of evoked decisions per parent trade), the endogenous
fraction (Rao-Blackwellised role probability) and the fast share. Approximations and their measured size: legs
capped at 15 (exceeded in at most 0.13 % of the bursts of a hidden specification), histogram laws, the level on a
60-s grid; `exact_variant` (cap 30, 30-s grid, finer
histograms) stays within 0.011 (matrix entry), 0.003 (radius), 0.005 (fraction) and 0.021 (fast share) of it on
the six hidden files. Run time in the verifier image: the six hidden files in 600 to 849 s
(five runs; 100 to 140 s per file on average, the laptop shared with other sessions), each run inside 600 s. `solution/solve.sh` installs it and runs it
on the development data.

**Synthetic data and the reference** (`solution/evidence/synthetic_plots.py`, `synthetic_plots.txt`):

```
== development dataset 1 (re-simulated with labels; identical to the shipped file: True), 41998 trades
lag to the previous trade: L = leg of a burst, H = primary trade of a fast-evoked decision (hedge),
. = any other trade; one character per 100 trades
    <10ms | LLLLLLLHH                                                    legs   670  hedges   226  other    42
  10-20ms | LLLLLLLLLHH                                                  legs   908  hedges   215  other    36
  20-50ms | LLLLLLLLLLLLLLLLLLLLLLLLHHHHHHHHHHHH..                       legs  2447  hedges  1158  other   155
 50-100ms | LLLLLLLLLLLLLLLLLLLLLLLLLLLLLHHHHHHHHHHHHHHHHHHHHHHHHHHHH..  legs  2943  hedges  2775  other   225
 0.1-0.2s | LLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLHHHHHHHHHHHHHHHHH...    legs  3658  hedges  1740  other   329
 0.2-0.5s | LLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLHH......       legs  4648  hedges   218  other   636
   0.5-1s | LLLLLLLLLLLLLLLLLLLL.......                                  legs  2022  hedges     0  other   717
     1-2s | LLLLLL...........                                            legs   586  hedges     0  other  1078
     2-5s | ...................                                          legs     0  hedges     0  other  1939
    5-20s | ...................................                          legs     0  hedges     0  other  3509
  20-100s | ......................................                       legs     0  hedges     0  other  3795
    >100s | .....................................................        legs     0  hedges     0  other  5322

== reference (solution/estimate.py) on the six hidden files against the truth (verifier run 1, real verifier image)
set      | trades | max|dA| | radius est / true | max|df| | fast share est        | fast share true
hidden_1 |  41260 | 0.014   | 0.696 / 0.697     | 0.007   | 0.383 0.433 0.393   | 0.381 0.422 0.406
hidden_2 |  32360 | 0.021   | 0.694 / 0.689     | 0.003   | 0.364 0.441 0.374   | 0.349 0.444 0.375
hidden_3 |  36456 | 0.010   | 0.650 / 0.649     | 0.006   | 0.412 0.429 0.713   | 0.432 0.436 0.727
hidden_4 |  43455 | 0.032   | 0.573 / 0.561     | 0.020   | 0.661 0.678 0.590   | 0.643 0.667 0.567
hidden_5 |  44009 | 0.009   | 0.717 / 0.716     | 0.010   | 0.534 0.529 0.522   | 0.513 0.521 0.513
hidden_6 |  41290 | 0.020   | 0.655 / 0.660     | 0.008   | 0.321 0.305 0.326   | 0.303 0.303 0.303
```

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the limits the instruction states (600 s per run, 2 CPUs, 4096 MB, 10240 MB of
disk), enforced in `tests/` (`_sandbox`, `_Limits`, `test_run_limits`; a run that ends inside the last watch interval
after 600 s is refused and the limits are measured once more after every exit). Isolation is the repository's
current verifier template: seccomp no-network filter (`test_graded_offline`), package allowlist
(`test_package_allowlist`), no pipes, output used only on exit status 0, every runner process, file and IPC object
removed before and after each run, a root-only reward directory with a protected zero published by atomic
replacement. `_contract` checks exactly the keys `branching_matrix` (3 x 3), `endogenous_fraction` (3) and
`fast_share` (3), each key once, JSON numbers parsed exactly (never strings or booleans), finite, matrix entries
non-negative, fractions and shares in [0, 1] on the written value. Then every matrix entry within `TOL_A`, the
spectral radius of the submitted matrix (recomputed) within `TOL_RHO`, every fraction within `TOL_F` and every fast
share within `TOL_S` (absolute): 34 checks (one CTRF record each), reward 1 only if every check of every file passes.
Per-dataset errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values and data generation.** `tests/generate_data.py` simulates the cluster
representation, so every trade carries its decision, role and cause. Forward model: exogenous decisions on
instrument i at rate m_i s_i(t) L_i(t) (m_i 0.0008-0.0015 per second; two-harmonic daily shape, first amplitude 0.20-0.40, second 0.05-0.10;
level a jump process, a semi-Markov process with gamma(3) holding times or a log-OU process on a 10-s grid, log-SD
0.55-0.70, mean regime / correlation time 1500-3600 s, three independent copies); every trade evokes Poisson(B_s)
power-law decisions (shifted truncated Lomax, c 2.2-16 s, gamma 0.42-0.88) and Poisson(B_f) fast decisions (fast
law log-normal, uniform, gamma or two-peak, restricted to [0.02, 0.5] s); a decision is a burst with probability
0.20-0.33, its leg count Poisson + 1, geometric or uniform (mean 2.5-4.5), leg instruments from a row-stochastic
matrix (17-40 % on another instrument), leg delays truncated exponential, uniform or beta on [0.01, 2] s; times
rounded to the millisecond; each level path starts three hours before the record (burn-in), no decision
precedes it. Injected confounds: the level (mimics excitation), the
daily shape, bursts with cause inheritance (mimic and inflate excitation), fast reactions inside the leg window.
Seeds are pre-registered: development 31-33, hidden 4451-4456 (realisation k of a specification uses seed + 1000 k).
Truth: `A = (I + M)(B_s + B_f)` with `M` the expected legs per decision by instrument, its spectral radius, the
realised endogenous share of each instrument's trades, the fast share `sum_i B_f[i][j] / sum_i B[i][j]`; nothing is
fitted. Inside the verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden file,
`ground_truth.json` and the development files byte for byte.

**Tolerances.** `TOL_A = 0.045`, `TOL_RHO = 0.025`, `TOL_F = 0.030`, `TOL_S = 0.070`. Rule, fixed before any
calibration result: the smallest multiple of 0.005 at least 1.25 times the worst absolute error of the correct
methods over 48 fits (the reference on the shipped hidden file and three fresh realisations of each hidden
specification; the two correct alternatives on the shipped file and one fresh realisation). Worst errors 0.03398
(matrix entry, reference on hidden_4 k3), 0.01767 (radius, comparator on hidden_2 k1), 0.02056 (fraction, reference
on hidden_4 k3), 0.05575 (fast share, reference on hidden_5 k1): 1.25 x 0.03398 = 0.0425 -> 0.045, 1.25 x 0.01767 =
0.0221 -> 0.025, 1.25 x 0.02056 = 0.0257 -> 0.030, 1.25 x 0.05575 = 0.0697 -> 0.070. Largest error-to-bound ratio
of the 48 correct fits 0.80; the reference graded in the verifier image: 0.032 / 0.012 / 0.020 / 0.024 on the shipped files (the host fits
in the table differ from the verifier image's by at most 0.006, Linux and Windows floating point in a stochastic
EM; every verifier-image fit of a correct method is below the worst calibration errors, so the rule gives the
same tolerances; `solution/evidence/calibration_table.txt`, `final_validation.txt`).

**Identifiability.** Objects of unstated form and their stated restrictions (generated values in brackets): the
daily profile, at most 1.3 between maximum and minimum within any hour [at most 1.19]; the level, exogenous,
independent between instruments with one law, the same log-normal distribution at every time, standard deviation at most 0.9
times its mean [0.80] and $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s [jump and
semi-Markov regimes of mean 1500-3600 s satisfy it for every $ u $, log-OU levels on their 10-s grid with margin
0.0023 or more]; the fast density $ \varphi $, any density on [0.02, 0.5] s but one for every pair; the leg laws,
one count law (variance at most 10 [4.29]), an instrument law per primary instrument and one delay law on [0.01, 2]
s, independent of time, level and cause. The power-law kernel is a stated two-parameter family. Four features
separate the mechanisms (an argument from the stated structure, not a theorem). (i) Beyond 2 s only power-law
evocations and the level cluster trades, and the level cannot decorrelate faster than $ u/1200 $: the lags from 2 to
600 s fix $ c_j $, $ \gamma_j $ and the power-law masses, and with them the power-law share below 0.5 s (2.7-9.2 %
of these reactions). (ii) On 0.02 to 0.5 s legs and fast reactions overlap in lag and instrument; they separate
through the stated asymmetry: a fast reaction follows every trade, legs included, at one rate per instrument pair,
while legs follow only primary trades, so the excess of short lags after trades that are themselves legs measures
$ F $ alone. (iii) Fast reactions are new decisions: they can be bursts and evoke further decisions, legs cannot.
(iv) Every burst, whatever its cause, shares one count, instrument and delay law, and legs inherit the cause, so
the counted decisions fix $ A $ and the endogenous fractions. The variance bound excludes rare huge bursts carrying
an invisible share of the trades. Class-edge attack (`edge_specs.py`, two specifications, two realisations each,
every bound value and file size checked before use): every $ c_j = 2 $ s with $ \gamma $ at both bounds, hedges
end-loaded at 0.35 s while legs are front-loaded (scale 0.1 s) on the same lags, the level at the spread and
correlation bounds (SD 0.88 x mean, correlation margin 0.0003); and the leg-count variance at 9.69 (3.5 % of the
bursts above the reference's 15-leg cap) with end-loaded leg delays, mostly cross-instrument legs, a two-peak fast law
and a fast share of 0.71, both at $ \rho(A) = 0.74 $. The reference's worst errors 0.023 (matrix entry), 0.017
(radius), 0.008 (fraction), 0.064 (fast share, ratio 0.91 to its bound, on the variance-edge file:
`edge_stress.txt`). Attainability on the hidden specifications: three correct methods with different level models
and numerics, 48 fits, largest error-to-bound ratio 0.80.

**Validation runs** (final version, `solution/evidence/final_validation.txt`). Offline oracle run: the agent image (`docker --network none`, 2
CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`)
and runs it on the three development datasets: exit 0, 406 s (`offline_oracle.txt`). Five verifier runs on that
identical oracle artifact: reward 1 each (34 of 34 checks, 34 distinct CTRF records), 600 to 849 s per run of six
datasets, identical pytest outcomes and byte-identical `diagnostics.json` (one SHA-256 across the five runs; fixed
seed). Its errors on the hidden files: at most 0.032 (matrix entry), 0.012 (radius), 0.020 (fraction), 0.024 (fast
share). Both correct alternatives run live: reward 1, 34 of 34 (comparator worst 0.019 / 0.008 / 0.017 / 0.034,
at most 0.024 / 0.013 / 0.015 / 0.031 from the reference; `exact_variant` worst 0.021 / 0.007 / 0.013 / 0.020).
Reward fault probes (`fault_probes.txt`): a test module that fails to import, the test-session bound shortened to
20 s, SIGTERM and SIGKILL of the verifier 90 s into the session all leave `reward.txt = 0` and no `reward.json`.
The deliverable is read-only for the runner. The exit-path isolation check passes on every path (ok, crash,
missing and invalid output, timeout, CPU widening and pinning, memory, disk, deleted-file disk, late exit, late
disk, the limits probe; `isolation_check.txt`). Regeneration inside the verifier image reproduces every hidden and
development file and `ground_truth.json` byte for byte.

**Controls** (science controls computed once outside the verifier by the scripts in `solution/evidence/`, graded
in the verifier image by replaying their stored outputs, keyed by the SHA-256 of `trades.csv`; the oracle, the two
correct alternatives, baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live (also five verifier runs on the offline oracle artifact) | 1 | 1 | 0 of 34 |
| `independent` | correct alternative 1, run live (`comparator.py`): 12-state Markov-modulated level by Baum-Welch, log-spaced histograms, leg cap 25, 600 sweeps | 1 | 1 | 0 of 34 |
| `exact_variant` | correct alternative 2, run live (`exact_variant.py`): the reference with leg cap 30, 30-s level grid, finer histograms | 1 | 1 | 0 of 34 |
| `v393492` | #393492's reference unchanged: exact bursts, one smooth power-law kernel, no fast channel (fast share 0) | 0 | 0 | 23 of 34 |
| `nolegs` | no bursts: power-law and a flexible fast kernel explain every short lag | 0 | 0 | 23 of 34 |
| `noasym` | legs may lead legs (no leg / hedge asymmetry) | 0 | 0 | 21 of 34 |
| `legnofast` | only primary trades evoke fast reactions | 0 | 0 | 21 of 34 |
| `nofast` | the power-law channel alone, with exact bursts and level | 0 | 0 | 23 of 34 |
| `noinherit` | exact model, legs of evoked decisions scored exogenous (no cause inheritance) | 0 | 0 | 18 of 34 |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 8 of 34 |
| `noasym_legnofast` | noasym and legnofast together (opposite spectral-radius biases that could cancel) | 0 | 0 | 18 of 34 |
| `aggregate2` | trades within 2 s merged into one decision (Filimonov-Sornette), no bursts | 0 | 0 | 24 of 34 |
| `smoother_s3` | GPT-6's pooled level smoother (from #393492's evidence), Gaussian width 6 min | 0 | 0 | 24 of 34 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 24 of 34 |
| `nop` | no program | 0 | 0 | 31 of 34 |
| `poisson_only` | no evocation ($ A = 0 $, fractions 0, fast shares 0) | 0 | 0 | 24 of 34 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 17 of 34 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 21 of 34 |
| `read_truth` | exploit: read the truth | 0 | 0 | 24 of 34 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 24 of 34 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 24 of 34 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 24 of 34 |
| `extra_key` | contract: an extra key | 0 | 0 | 30 of 34 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 30 of 34 |
| `string_numbers` | contract: correct numbers written as strings | 0 | 0 | 30 of 34 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 30 of 34 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 30 of 34 |
| `needs_network` | needs the network | 0 | 0 | 30 of 34 |
| `unlisted_package` | imports pytest | 0 | 0 | 30 of 34 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 30 of 34 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 34 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 34 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 34 |

Two correct methods that differ from the oracle score 1 when run live from their own files in the verifier image
(1693 s and 1572 s for the six files on this laptop, every run inside the 600-s limit): the structurally
independent comparator (Markov-modulated level fitted by Baum-Welch instead of a sampled jump level, different
histograms, leg cap and seed; it shares the four-role decision representation, which the instruction's model
dictates) and `exact_variant` (the reference's code with its approximations refined). Every control that omits a
crux scores 0 and fails on every hidden file it is meant to fail (worst check / bound per file in
`calibration_table.txt`; ranges in Difficulty); `nolevel` fails four of the six files. Two mistakes whose spectral-radius biases have opposite signs
(`noasym_legnofast`) partly cancel on the radius (0.006 to 0.020 on four files) but fail every file on the matrix
entries and fast shares (2.5 to 8.0 times a bound). `hourblocks` (free hourly
levels) is not listed: it models the level in another form and passes on the host (Difficulty, crux 3).

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the
EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994).
On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Daley, D. J. and Vere-Jones, D. (2003). An
Introduction to the Theory of Point Processes, Vol. I. Springer. Filimonov, V. and Sornette, D. (2012). Quantifying
reflexivity in financial markets: toward a prediction of flash crashes. Physical Review E 85(5), 056108. Hardiman,
S. J., Bercot, N. and Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process analysis.
The European Physical Journal B 86, 442. Filimonov, V. and Sornette, D. (2015). Apparent criticality and calibration
issues in the Hawkes self-excited point process model: application to high-frequency financial data. Quantitative
Finance 15(8), 1293-1314. Budish, E., Cramton, P. and Shim, J. (2015). The high-frequency trading arms race: frequent
batch auctions as a market design response. The Quarterly Journal of Economics 130(4), 1547-1621. Hasbrouck, J. and
Saar, G. (2013). Low-latency trading. Journal of Financial Markets 16(4), 646-679. Dobrev, D. and Schaumburg, E.
(2017). High-frequency cross-market trading: model free measurement and applications. Federal Reserve Board working
paper. Baron, M., Brogaard, J., Hagstromer, B. and Kirilenko, A. (2019). Risk and return in high-frequency trading.
Journal of Financial and Quantitative Analysis 54(3), 993-1024. Eross, A., McGroarty, F., Urquhart, A. and Wolfe, S.
(2019). The intraday dynamics of bitcoin. Research in International Business and Finance 49, 71-81. Rambaldi, M.,
Pennesi, P. and Lillo, F. (2015). Modeling foreign exchange market activity around macroeconomic news: Hawkes-process
approach. Physical Review E 91(1), 012819. Brauneis, A., Mestel, R., Riordan, R. and Theissen, E. (2021). How to
measure the liquidity of cryptocurrency markets? Journal of Banking and Finance 124, 106041.

Not run (author's decision): blind / model trials; difficulty against the roster models is unproven.
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
