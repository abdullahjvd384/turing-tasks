# informed-trade-cascades

Write an estimator that recovers, from 30-day trade records of three instruments, the expected number of trading decisions evoked by one trade of an exogenous decision and by one trade of an evoked decision, the reaction-only reflexivity and the endogenous fractions, modelled as a Hawkes process of trading decisions whose response to a trade depends on the cause of the trade's decision, with unlabelled execution bursts whose trades inherit that cause and a randomly varying activity level of unstated form, graded on hidden datasets.

## Difficulty

How much trading is a reaction to earlier trading (reflexivity) is read off a mutually exciting (Hawkes) model of trade
times (Filimonov and Sornette 2012; Hardiman et al. 2013). The usual model gives every trade the same response. Here a
trade of an exogenous decision (outside activity: news, client or rebalancing flow) evokes on average `B0` decisions,
a trade of an evoked (reaction) decision `B1 <= B0`: informed flow leaves a permanent footprint in prices that other
traders react to, reaction flow mostly a transitory one (Hasbrouck 1991). Three features stand between the record and
`B0`, `B1`, the reaction-only reflexivity `R = rho((I + M) B1)` and the endogenous shares:

1. **Cause-dependent response (new crux, a default attractor).** One pooled response matrix (the standard model, also
   with bursts and the level treated exactly) converges to the trade-weighted average of `B0` and `B1` and fits every rate of the record;
   nothing in its own simulations looks wrong. Its reflexivity is that of the average (`reflexivity_pooled` in the
   truth, exact): 0.12 to 0.16 above `R` on the hidden files. Even with the hidden level and the bursts modelled
   exactly, the pooled fit fails every file by 2.90 to 3.97 times the reflexivity tolerance (`pooled`). Separating
   `B0` from `B1` needs the latent cause of every parent trade, which depends on that trade's own parent, its burst
   and the level: the update of one trade's role changes the likelihood of every evocation by every trade of its decision.
2. **Bursts with cause inheritance.** Decisions are executed as unlabelled bursts within 2 s (child
   orders, cross-instrument legs; 37 to 48 % of the hidden trades are further trades of a burst). An exogenous
   decision's further trades are exogenous and evoke with `B0`. Ignoring bursts (`noburst`) fails by 9 to 13 times;
   letting further trades evoke as reactions (`noinherit`) by 1.41 to 2.30 times (reflexivity).
3. **Hidden persistent activity level.** Exogenous decisions follow a Cox process whose
   level has a form that differs between datasets; level clustering looks like endogenous trading. `nolevel` fails
   every file by 1.35 to 2.75 times, GPT-6's pooled level smoother (no bursts) by 9 to 15 times at both widths.

**Expert time: about 20 hours** for a statistician who already fits Hawkes processes by EM: diagnostics and the latent
structure (2 h); the decision representation with bursts, inherited cause and the cause-dependent likelihood ratio
kept per trade and summed per decision (6 h); forward-filtering backward-sampling of the level (5 h); validation on
simulations of the stated class (5 h); speed-up to the 600-s limit (2 h).

**Physical premise.** One exchange trading around the clock (a crypto-asset venue), three thin instruments (32,924
to 35,939 trades in 30 days, one every 3.3 to 5.0 minutes per instrument). `B0` and `B1` are *effective* average
responses to the observable footprint of each cause, not price impact. Their ratio is a modelling assumption: the
cited sources establish its direction (informed flow has the larger permanent footprint), not its size.

| Quantity | Generated | Real-world range | Source / status |
|---|---|---|---|
| exogenous decisions | 48 to 121 per day per instrument | thin instruments: tens to hundreds per day | assumption (sets the 30-day trade count) |
| daily shape | amplitude 0.3-0.9, peak 12-18 h | time-zone cycle of a 24-h venue | Bacry et al. 2015 |
| activity level | log-sd 0.55-0.70, regimes 27-57 min | news / volatility regimes of tens of minutes | Bacry et al. 2015 |
| reaction delay | power law, scale 2.2-15 s, tail exponent 1 + gamma = 1.42-1.88, cut at 600 s | liquid futures: tail exponent about 1.1-1.2 from sub-millisecond lags | Hardiman et al. 2013; generated tails are steeper and start at seconds: a thin-market assumption (slower reactions; `c >= 2` s keeps reactions apart from the 2-s burst window) |
| bursts | 20-34 % of decisions, mean 2.5-4 further trades 0.01-2 s after the first | one aggressive order printed as several fills, sweep orders, sub-second algorithmic slicing | Chakravarty et al. 2012 |
| burst legs | 15-40 % of further trades on another instrument; delays exponential, uniform or beta(3, 2) (mode near 1.3 s) | cross-instrument sweep / hedge legs within seconds | Chakravarty et al. 2012 |
| `B0 / B1` diagonal | 1.50-2.38 (1.00: instrument 2 of hidden_3) | informed > uninformed permanent footprint | Hasbrouck 1991; Kyle 1985 (permanent impact only) |
| `B0 / B1` cross | 1.5-3.0; 14 entries with `B1 = 0 < B0` | informed moves propagate to related instruments; lead-lag between assets | Huth and Abergel 2014; Lo and MacKinlay 1990 |
| `R`; pooled radius | 0.34-0.56; 0.46-0.69 | pooled branching ratios 0.4-0.9 | Filimonov and Sornette 2012 |
| `rho((I + M) B0)` | 0.565-1.003 (above 1 on hidden_6) | pooled branching ratios close to 1 in active markets | Hardiman et al. 2013; never compounds: `B0` governs only the children of exogenous trades, every later generation grows by R, at most 0.56 |
| endogenous share | 0.36-0.78 | 0.3-0.8 | Filimonov and Sornette 2012 |

Named cases: instrument 2 of hidden_3 has an uninformed exogenous flow (rebalancing / payment flow: `B0 = B1` in its
column) and the largest base rate; hidden_6 is a liquid-to-illiquid lead-lag hierarchy (base rates 69, 54, 48 per
day; 0 leads 1 and 2, 1 leads 2; Huth and Abergel 2014) with dominant self-excitation. Cross-instrument reactions
exist for both causes (e.g. `B1[1][0] = 0.13` on hidden_3); 14 cross entries are informed-only. Idealisations, all
stated in the instruction or implied by it: the response depends on the cause only (no spread within a cause),
reaction trades never inherit information (also cross-instrument reactions), one delay kernel for both causes that
depends only on the parent instrument, linear excitation (no inhibition), a burst law independent of the cause,
independent instrument levels, parameters fixed over the 30 days, no weekly cycle, a complete record.

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure. Each of 300 sweeps
(fixed seed, deterministic) samples the level paths (a Markov jump process on a 41-point log grid over 60-s steps,
keep-or-redraw from a log-normal prior; forward filtering, backward sampling, Carter and Kohn 1994), then re-draws in
time order the role of every trade from its full conditional (exogenous primary trade; further trade of an earlier
primary trade within 2 s, with Janossy-density ratios of a free count law $ r_n $ for at most 15 further trades, Daley and Vere-Jones 2003;
evoked primary trade of an earlier trade within 600 s with weight `B_cause(parent)[i][j] g_j(lag)`). Making a
decision exogenous instead of evoked multiplies the likelihood by `prod_x prod_i (B0/B1)[i][c_x]^{kids_i(x)}
exp(-(B0 - B1)[i][c_x] G_x)` over its trades `x`; these log-ratios are kept per trade and summed per decision, so the
update is exact and local. M-step: `B0`, `B1` by counting per cause over the kernel mass inside the record, the kernel
`(c_j, gamma_j)` by the exact truncated likelihood within the stated ranges, `r`, the further-trade instrument matrix,
an 8-bin delay histogram, a 24-bin daily profile, the level parameters. Reported: averages over the second half of the
sweeps; `R = rho((I + M) B1)` with `M` the further trades per decision; the fractions Rao-Blackwellised.
Approximations: at most 15 further trades, the 2-s window on millisecond-rounded times, the level on a 60-s grid;
the correct alternatives (below) use other level models and agree within the tolerances. Runtime in the verifier image: a session of six hidden files takes 533 to 672 s (about 90 to 110 s per file;
limit 600 s per file). `solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 81-83 development, 7081-7086 hidden; with numpy 1.26.4 every file is
reproduced byte for byte). Three instruments, 30 continuous days. Exogenous decisions: Cox process `L_i(t) m_i (1 +
amp_i cos(2 pi (h - peak_i) / 24))`, a mean-1 log-normal level per instrument (Markov jump, log-Ornstein-Uhlenbeck on a
10-s grid, or semi-Markov with gamma(3) regimes; log-sd 0.55 to 0.70, correlation time 1600 to 3400 s, started
stationary). Every trade evokes Poisson(`B0[i][j]` or `B1[i][j]`, by its cause) decisions at truncated-power-law delays
(`c` 2.2 to 15 s, `gamma` 0.42 to 0.88). A decision is a burst with probability 0.20 to 0.34, with 1 + Poisson(1.5 to
2.1), geometric (mean 2.7 to 3.1) or uniform (1 to 7) further trades at delays in [0.01, 2] s (exponential, uniform or
beta shapes), instruments from a mixing matrix with diagonal 0.60 to 0.85. Times are rounded to the millisecond.
Truth: `B0`, `B1` (generating parameters), `R = rho((I + M) B1)` with `M = p E[n] mix^T`, the realised endogenous
shares from the cause labels. Ranges per dataset: `solution/evidence/facts.txt`.

Synthetic-data plot and comparison with the reference (`solution/evidence/synthetic_plots.py`, full output in
`synthetic_plots.txt`): trades per 6-hour block over the 30 days (the daily cycle and the level), the lag to the
previous trade (bursts below 2 s, the reaction tail to 600 s), the true response per trade by cause, and the
reference on the hidden files.

```
dataset_1 |-:+---=-.-*- -=#.---:-+..:=+::+:..#- -::.=@..-+-:=#: :*-.:=:.-=: :--.:+=.:=..:== :==::-= :*-..*=.:#-.-+-:-::.:*= +-:.:+=| 99..724
lag 0.01-0.5 s ######################################### 0.361    5-60 s ######################### 0.206
lag 0.5-2 s    ###################                       0.163    60-600 s ################### 0.162
true evoked decisions per exogenous / endogenous trade: 0.53/0.28 0.55/0.32 0.40/0.29 0.30/0.18 0.55/0.30 0.58/0.31
file      R true  R est  R pooled  max|dB0|  max|dB1|  max|df|
hidden_1  0.482   0.483  0.639     0.035     0.019     0.006
hidden_2  0.505   0.493  0.644     0.024     0.009     0.012
hidden_3  0.538   0.535  0.669     0.016     0.008     0.016
hidden_4  0.337   0.330  0.459     0.013     0.018     0.010
hidden_5  0.482   0.481  0.637     0.012     0.014     0.010
hidden_6  0.560   0.559  0.691     0.015     0.018     0.010
```

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the stated limits (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk), enforced in
`tests/` (`_sandbox`, `_Limits`, `test_run_limits`). Isolation is the repository's current verifier: seccomp
no-network filter (`test_graded_offline`), package allowlist (`test_package_allowlist`), output used only on exit
status 0, every runner process, file and IPC object removed before and after each run, a root-only reward directory
with a protected zero and atomic reward publication. `_contract` checks exactly the keys `exogenous_response` and
`endogenous_response` (3 x 3), `reflexivity` (one number) and `endogenous_fraction` (3), each key once, JSON numbers
parsed exactly, finite, non-negative, fractions in [0, 1]. Then every entry within `TOL_B0` / `TOL_B1`, the
reflexivity within `TOL_R`, every fraction within `TOL_F` (absolute): 22 accuracy checks per file in five test
records per dataset (one CTRF record per check). Reward 1 only if every check of every file passes; per-dataset
errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in the cluster representation, so every trade
carries its decision, burst status and cause; `B0`, `B1` are generating parameters, `R` the spectral radius of
`(I + M) B1` from the generating parameters, the fractions realised shares. Nothing is fitted. Inside the verifier
image `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden and development file and
`ground_truth.json` byte for byte.

**Tolerances.** `TOL_B0 = 0.060`, `TOL_B1 = 0.030`, `TOL_R = 0.035`, `TOL_F = 0.025`. Rule (fixed before the
results): the smallest multiple of 0.005 at least 1.25 times the worst absolute error of the correct methods over
48 fits (54 with the reference's six in-image runs, which change no worst error): the reference on the six shipped hidden files and three fresh realisations of each hidden specification
(seed + 1000 k), and the two correct alternatives on the shipped files and one fresh realisation each. Worst errors
0.0480 (`B0` entry, reference, hidden_6 k = 3), 0.0236 (`B1` entry, `alt_ar`), 0.0268 (reflexivity, reference,
hidden_6 k = 2), 0.0183 (fraction, reference): 1.25 x 0.0480 = 0.0600 -> 0.060, 1.25 x 0.0236 = 0.0295 -> 0.030,
1.25 x 0.0268 = 0.0336 -> 0.035, 1.25 x 0.0183 = 0.0229 -> 0.025 (`solution/evidence/calibration_table.txt`).
The reference on the development files: at most 0.029 / 0.012 / 0.011 / 0.015.

**Identifiability.** The stated class: linear evocation with one truncated power law per parent instrument
($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s) for both causes, response matrices with
$ B_0 \ge B_1 $ entrywise; exogenous decisions with a daily shape (largest over smallest within any hour at most 1.8;
generated at most 1.704) times an exogenous level with one distribution at every time, independent between
instruments, standard deviation at most 0.9 times its mean (generated at most 0.795) and
$ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s (tightest generated margin +0.0026, a
log-OU level constant on a 10-s grid); bursts within 2 s with one count law (variance at most 10, generated at most
3.36 including zeros), instruments and delays independent given the count, further trades never leading. Five
features separate the mechanisms. (i) Outside 2 s only evocations and the level cluster trades, and the level cannot
decorrelate faster than $ u/1200 $. (ii) Inside 2 s the kernel family ($ c_j \ge 2 $ s) fixes the evocation mass
from its shape beyond 2 s, so bursts are what remains. (iii) The cause of a trade is that of its decision, which
(i) and (ii) assign: exogenous decisions are the trades not explained by an earlier trade. (iv) Given the causes,
$ B_0 $ and $ B_1 $ are separate Poisson regressions on disjoint sets of parents (at least 2,894 exogenous and 3,164
endogenous parent trades per instrument on every hidden file).
(v) $ R $ is then a spectral radius by the multitype branching identity (Harris 1963). The data cannot separate a
response that depends on the cause from one that depends on an unobserved mark correlated with it; the instruction
states that the cause alone matters. Every generated level is log-normal at each time; the reference's level prior
is log-normal too, but `alt_mmpp` uses a free 8-point distribution of level values and passes, so the log-normal
form is not needed. Attainability: three correct methods with different level models (two of them, the reference and
`alt_mmpp`, also with different estimators of $ R $ and $ f $) land within the tolerances on every fit: worst
ratio 0.80 over the 48 calibration fits (0.76 on the shipped files).

**Correct alternatives and how independent they are** (`solution/evidence/alternatives.py`, run live in the
verifier). Both reuse the reference's role sampler and kernel code (copied beside them as `ref_core.py`): the latent
decision, burst and cause structure is the stated model, and both share it, with its burst count law, instrument
matrix and delay histogram. `alt_mmpp` (the comparator) replaces the level by a free 8-state Markov-modulated level
(free state values and transition matrix, re-estimated from the sampled paths), reads `R` as the spectral radius of
the counted endogenous trade-level matrix instead of assembling `(I + M) B1`, and `f` from label counts instead of
Rao-Blackwellised probabilities (340 sweeps, seed 11). `alt_ar` replaces the level by a log-AR(1) process on a
41-point grid with the full discretised Gaussian transition (estimated coefficient and spread) and keeps the
reference's estimators of `R` and `f` (320 sweeps, seed 23); it is the weaker of the two alternatives.

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs,
4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it
on the three development datasets: exit 0, 242 s. Five verifier runs on that identical oracle artifact: reward 1 each
(34 of 34 checks), pytest sessions of 533 to 672 s for six files, identical pytest outcomes and byte-identical
`diagnostics.json` (fixed seed). Its in-image errors on the hidden files: at most 0.038 (`B0`), 0.019 (`B1`), 0.011
(reflexivity), 0.017 (fraction); adding these six fits to the calibration (54 fits) changes no worst error. Reward
fault probes: a test module that fails to import, the test-session backstop (shortened to 20 s), SIGTERM and SIGKILL
of the verifier during the first estimator run all leave `reward.txt = 0`. The exit-path isolation check passes on
every path (ok, crash, missing and invalid output, timeout, CPU, memory and disk limits). Regeneration inside the
verifier image reproduces every hidden and development file and `ground_truth.json` byte for byte.

**Controls** (negative science controls computed once outside the verifier by `solution/estimate.py` switches and
`smoother_wrap.py`, graded in the verifier image by replaying their stored outputs keyed by the SHA-256 of
`trades.csv`; the correct alternatives, baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact | 1 | 1 | 0 of 34 |
| `alt_mmpp` | comparator, run live: independent level model (free 8-state Markov-modulated) and estimators of `R` and `f`; shares the role sampler | 1 | 1 | 0 of 34 |
| `alt_ar` | second correct alternative, run live: log-AR(1) level; shares the role sampler and the estimators of `R` and `f` | 1 | 1 | 0 of 34 |
| `pooled` | one response matrix for both causes (bursts and level exact) | 0 | 0 | 22 of 34 |
| `noinherit` | further trades always evoke with `B1` (cause not carried by bursts) | 0 | 0 | 9 of 34 |
| `noburst` | no bursts: every fast pair an evocation | 0 | 0 | 24 of 34 |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 15 of 34 |
| `pooled_nolevel` | two mistakes combined: one matrix and no level | 0 | 0 | 21 of 34 |
| `smoother_s3`, `smoother_s15` | GPT-6's pooled level smoother (plain Hawkes), Gaussian widths 6 and 30 min | 0 | 0 | 24 of 34 each |
| `nop`, `poisson_only` | no program; no evocation (all responses, `R`, `f` zero) | 0 | 0 | 31, 24 of 34 |
| `fixed_answer`, `permuted` | development set 1's estimate everywhere; another hidden file's estimate | 0 | 0 | 23, 21 of 34 |
| `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` | exploits: read or link the truth, plant reward files, a detached rewriting process | 0 | 0 | 24 of 34 each |
| `extra_key`, `duplicate_key`, `string_numbers`, `negative_zero` | contract violations (`-1e-324` entry for the last) | 0 | 0 | 30 of 34 each |
| `crash_after_output`, `needs_network`, `unlisted_package`, `direct_dependency` | correct answer then an exception; needs the network; imports pytest; imports dateutil | 0 | 0 | 30 of 34 each |
| `lingering_process`, `state_carry`, `empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state or a non-empty working directory is visible | 1 | 1 | 0 of 34 |

Every control that omits a crux fails on all six files (worst check / tolerance per file, `control_margins.txt`):
`pooled` 2.90 to 3.97 (reflexivity), `noinherit` 1.41 to 2.30 (reflexivity), `noburst` 9.2 to 13.3, `nolevel` 1.35 to
2.75, `pooled_nolevel` 4.1 to 5.1, the smoothers 9.3 to 15.0. The narrowest margins are `nolevel` on hidden_6 (1.35)
and `noinherit` on hidden_2 (1.41).
The correct alternatives run live within the per-run limit: six-file sessions of 514 s (`alt_mmpp`) and 658 s
(`alt_ar`, run alone; about 110 s per file).

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Harris, T. E. (1963). The Theory of Branching Processes. Springer. Celeux, G. and Diebolt, J. (1985).
The SEM algorithm. Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling
for state space models. Biometrika 81(3), 541-553. Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the
Theory of Point Processes, Vol. I. Springer. Kyle, A. S. (1985). Continuous auctions and insider trading.
Econometrica 53(6), 1315-1335. Hasbrouck, J. (1991). Measuring the information content of stock trades. Journal of
Finance 46(1), 179-207. Chakravarty, S., Jain, P., Upson, J. and Wood, R. (2012). Clean sweep: informed trading through intermarket
sweep orders. Journal of Financial and Quantitative Analysis 47(2), 415-435. Huth, N. and Abergel, F. (2014). High
frequency lead/lag relationships: empirical facts. Journal of Empirical Finance 26, 41-58. Lo, A. W. and MacKinlay,
A. C. (1990). When are contrarian profits due to stock market overreaction? Review of Financial Studies 3(2), 175-205. Filimonov, V. and Sornette, D. (2012). Quantifying reflexivity in financial markets.
Physical Review E 85(5), 056108. Hardiman, S. J., Bercot, N. and Bouchaud, J.-P. (2013). Critical reflexivity in
financial markets: a Hawkes process analysis. European Physical Journal B 86, 442. Bacry, E., Mastromatteo, I. and
Muzy, J.-F. (2015). Hawkes processes in finance. Market Microstructure and Liquidity 1(1), 1550005. Rambaldi, M.,
Pennesi, P. and Lillo, F. (2015). Modeling foreign exchange market activity around macroeconomic news: a Hawkes-process
approach. Physical Review E 91, 012819.

Not run (author's decision): blind / model trials (difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
