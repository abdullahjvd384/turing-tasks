# informed-trade-reflexivity

Write an estimator that recovers, from 30-day trade records of three instruments, the trade-level response of
trading to exogenous trades (`A_X`), the damping `kappa` by which the response to endogenous (reactive) trades is
weaker, and the endogenous share of each instrument's trades; the spectral radius of the feedback matrix
`A_N = kappa A_X` is checked as well. Execution bursts that inherit their decision's cause, imperfect recognition of
each trade's cause by the reacting traders, and a randomly varying activity level (a common factor shared by the
three instruments times an instrument factor, forms unstated) are part of the record; graded on hidden datasets.

## Difficulty

How much trading reacts to earlier trading (reflexivity) is read off a mutually exciting (Hawkes) model of trade
times: the spectral radius of its branching matrix (Filimonov and Sornette 2012; Hardiman et al. 2013); execution
bursts inflate it unless the latent decisions are rebuilt (Filimonov and Sornette 2015). The standard model gives
every trade the same evoking strength. Here a trade's strength depends on its latent cause: a trade of an exogenous
decision evokes `B_X` on average, a trade of an evoked decision only `kappa B_X` (`kappa` 0.22 to 0.50; each trade's
cause is read wrongly with probability `e` up to 0.15, and a misread trade draws the other cause's response).
Whether the feedback is near critical is decided by `rho(A_N) = kappa rho(A_X)` (0.16 to 0.40), not by the radius of
the pooled matrix a standard fit returns (0.35 to 0.54 here).

1. **Cause-dependent fertility (new crux; default attractor that the agent's own checks cannot see).** Nothing in
   the record marks a cause; it is inferred jointly with the cascade, and the cause of a trade changes the
   likelihood of all its children: flipping one primary trade between exogenous and evoked flips the cause of its
   whole decision and re-prices every decision evoked by any trade of it. A pooled fit is not visibly wrong: a
   one-matrix model with `A' = A_X (I + (1 - kappa) A_X)^{-1}` has exactly the same expected number of descendants
   per exogenous trade, `A_X (I - kappa A_X)^{-1}`, so in expectation the counts, the endogenous shares and the burst
   structure are the same. Fitting one fertility for both causes (`shared`: a standard burst-aware Hawkes model with
   the exact burst, inheritance and level structure) returns `kappa = 1` and a feedback radius too high by +0.14 to
   +0.28 ("apparent criticality"), and fails every hidden file by 3.5 to 5.4 times a bound, while its endogenous
   fractions stay within 0.015 to 0.038 of the truth. Letting only exogenous trades evoke (`firstgen`, `kappa` at its
   floor) fails by 2.5 to 6.5 times. Section 3 of the synthetic plots shows why naive conditioning does not help even
   with the true labels: the excess activity after endogenous trades is 0.69 to 1.25 times that after exogenous ones,
   because the rest of the trade's cluster reacts in the same lag bins.
2. **Execution bursts with cause inheritance.** One decision is executed as several trades within 2 s; the legs of
   an evoked decision are endogenous children of the decision's parent and carry its weight law, the legs of an
   exogenous decision are exogenous. Ignoring bursts (`nobursts`) fails by 6.5 to 9.6 times, scoring legs of evoked
   decisions as exogenous (`noinherit`) by 4.1 to 6.8 times; GPT-6's pooled level smoother (plain Hawkes, no bursts,
   one fertility) by 7.0 to 9.3 times at both widths.
3. **A common activity factor (weaker crux).** The level is `L_i = C D_i`. Leaving it out (`nolevel`, daily profile
   only, rest exact) fails every file by 2.4 to 3.7 times; three independent levels (`indep`) fail 4 of 6 files by
   1.24 to 1.50 times (endogenous fractions) and pass two (0.76, 0.94): reward 0, but a near miss, so this is the
   weaker crux.

Ratios are the worst check over its bound per hidden file (`solution/evidence/control_margins.txt`). The data are
synthetic, so the truth is known by construction. This is work for statisticians and econophysicists who fit
self-exciting point processes to market data.

**Expert time: about 20 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics and the
recognition that a pooled fit's counts cannot reveal a cause-dependent response (3 h); the cluster representation
with the cause-dependent fertility factor over whole decisions, Janossy factors for the unrestricted burst law and
cause inheritance (7 h); forward-filtering backward-sampling of the common and instrument factors (3 h); the joint
M-step for `B_X` and `kappa` with the kernel profiled, and the treatment of the misreading weights (2 h); validation
on simulations of the stated class including its edges (4 h); speed-up to the 600-s limit (1 h).

**Physical premise.** One venue that trades around the clock (a crypto-asset venue), three thinly traded pairs.
Exogenous decisions are driven by outside information (informed traders, news); evoked decisions are momentum-type
reactions to earlier prints by algorithmic liquidity takers. Bursts are the legs of one decision executed within 2 s
(a marketable order sliced into child orders, or the legs of a multi-pair order). *Observability of the cause:*
reacting traders see every print on the public trade feed at print time with its clip size; the record given to the
program keeps only the times. Prints of one decision arrive within 2 s and form a visible run (Hasbrouck and Saar
2013, "strategic runs"), so the size of the whole decision is visible to them, legs included. Informed traders trade
larger (Easley and O'Hara 1987: trade size signals information) and reactive decisions are small, so a momentum
trader reacts more to prints of large decisions. The reading is imperfect, and the model says so: each trade's cause
is read wrongly with probability `e` (0.05 to 0.15 per dataset, stated at most 0.15), independently per trade, and a
misread trade draws the other cause's response (weight 1 instead of `lambda`, or `lambda` instead of 1). `kappa` is
the ratio of the expected responses to an endogenous and an exogenous trade, misreadings included; `A_X` is the
expected response to an exogenous trade. The claimed linkage is exactly that one: the response depends on the cause
as read from the decision's size, nothing else (no lag dependence, no dependence on the trade's place in its
decision). Mean-reverting and liquidity-providing reactions, which would respond more to reactive trades, are not
modelled; `kappa < 1` assumes the momentum-type reactions dominate.

| Quantity | Generated (hidden; development in brackets where wider) | Real-world range | Source / status |
|---|---|---|---|
| trades per pair per day | 304-477 (30 days; 28,732-40,967 trades per file, development 30,944-39,116) | thin pairs: hundreds to a few thousand per day | assumption (venue choice) |
| exogenous decisions | 86 to 156 per pair per day | tens to hundreds per day for thin pairs | assumption (sets the trade count) |
| daily shape | amplitude 0.18-0.51, peak 12-18 h; at most 1.167 within any hour (stated amplitude at most 0.65) | 24-h activity cycle of crypto trading, peaking with the major stock-market openings | Eross et al. 2019 |
| activity level | `L_i = C D_i`: common factor log-sd 0.60-0.65 (0.58-0.65), instrument factor 0.28-0.32, never above the common factor's; standard deviation 0.75-0.82 of the mean (0.74-0.82); correlation of `log L_i` and `log L_k` 0.78-0.83 (0.77-0.83); regimes / correlation time 25-60 min per factor | activity regimes of tens of minutes; activity and liquidity co-move across related securities | Bacry, Mastromatteo and Muzy 2015; Chordia, Roll and Subrahmanyam 2000 |
| reaction delay | power law, scale 2.2-16 s, tail exponent 1 + gamma = 1.42-1.88, cut at 600 s; median 6.5-17.6 s, 10-27 % within 2 s, 78-85 % within 60 s | power-law kernels from milliseconds to minutes in liquid futures | Hardiman, Bercot and Bouchaud 2013; the slower start (`c >= 2` s) is a thin-market assumption |
| response `rho(A_X)` | 0.451-0.801 | pooled Hawkes endogeneity 0.3-0.9 reported for liquid markets (our pooled fit: 0.35-0.54) | Filimonov and Sornette 2012; Hardiman et al. 2013 |
| damping `kappa` | 0.22-0.50 (stated 0.1-0.7); weight `lambda` of a trade read as reactive 0.11-0.41; misreading `e` 0.05-0.15; `rho(A_N)` 0.160-0.400 | not measured directly; larger decisions of informed traders draw more reaction | assumption, motivated by Easley and O'Hara 1987 |
| bursts | probability 0.22-0.38 per decision; legs per burst mean 2.4-4.5, 95th percentile 5-9, 99th 5-13 (above 15 in at most 0.37 % of bursts, hidden_5); 0.01-2 s after the primary; on the primary's pair with probability 0.60-0.85 | algorithmic child-order runs within a second | Hasbrouck and Saar 2013 ("strategic runs"); cross-pair share an assumption |

hidden_6 has strong responses of pairs 1 and 2 to pair 0 (0.30 each, against 0.03 to 0.04 in the other direction and
0.10 self-responses): pair 0 is the most liquid quote of the shared token and leads price discovery, the other two
follow it through cross-pair arbitrage (Makarov and Schoar 2020 document the arbitrage linkage of crypto markets). In
hidden_3 pair 2 is weakly self-exciting (0.12) and weakly coupled to the others (0.04 to 0.06): a quote pair traded
mostly by outside flow. Idealisations, all stated in the instruction: one weight law for all pairs, misreading
independent per trade, the delay density independent of the parent's cause and weight, a power law truncated at
600 s, one burst law for both causes, a complete record.

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the cluster representation (Hawkes and Oakes
1974). Each of 300 sweeps (seed 0, deterministic) re-draws in time order the role of every trade from its full
conditional: primary trade of an exogenous decision (rate `L_i(t) phi_i(hour)`); leg of an earlier primary trade
within 2 s, through Janossy-density ratios `(n + 1) p_{n+1} / p_n` of a free count law with at most 15 legs, a free
instrument matrix and an 8-bin delay histogram (Daley and Vere-Jones 2003); or primary trade of a decision evoked by
an earlier trade within 600 s, with weight `w_z B_X[i][j] g_j(lag)`, `w = 1` for an exogenous parent and `kappa` for
an endogenous one. Each trade's weight is replaced by its expectation given the cause: the stated two-point weight
law (1 or `lambda`, with probabilities set by `e`) is approximated by its mean, which keeps `A_X` and `kappa` (both
defined as expectations) but ignores the extra spread of a trade's offspring count. The cause-dependent factor:
changing a primary trade's role flips the cause of every trade of its decision (legs inherit it), so its conditional
carries, for each such trade `m`, `prod_i (w_z B_X[i][c_m])^{n_i(m)} exp(-w_z B_X[i][c_m] G_m)` (`n_i(m)` decisions
currently evoked by `m`, `G_m` its kernel mass inside the record). The level is sampled as the stated product
`C D_i`: each factor a Markov refresh process on a 37-point log grid over 60-s steps, the instrument factors given the
common one, then the common factor given them (forward filtering, backward sampling, Carter and Kohn 1994). M-step:
`(c_j, gamma_j)` by the exact truncated likelihood with `B_X` profiled out (`sum log g - n log(E_X + kappa E_N)`),
then `B_X` and `kappa` by a closed-form alternation, the burst law, a 24-bin daily profile and the factor laws.
Reported, averaged over the second half of the sweeps: `A_X[i][j]` = endogenous instrument-`i` trades (evoked
primaries and their legs) whose parent is on `j`, divided by the kernel mass of the exogenous `j` parents plus
`kappa` times that of the endogenous ones; `kappa`; the endogenous fractions as Rao-Blackwellised probabilities. Half
a pseudo-child per entry keeps a `B_X` entry from sticking at 0. Approximations and their size: the mean weight in
place of the two-point law (mean `kappa` error over the four calibration realisations of each hidden specification
-0.011 to +0.024, mean `rho(A_N)` error -0.004 to +0.013; the spread, up to 0.057 for `kappa` on hidden_6, is in the
calibration); at most 15 legs per burst (exceeded by at most 0.37 % of bursts in the hidden specifications, by about
1.7 % at the class-edge set edge_1, where the reference stays within 0.46 of every bound); a 24-bin daily profile
(the stated cosine shape varies by at most 1.167 within an hour at the generated amplitudes, so a bin's constant is
within about 8 % of the shape); the level on a 60-s grid (factor regimes and correlation times of at least 1500 s, so
at most 4 % of the steps contain a factor change); windows applied to millisecond-rounded times with a 1.5-ms margin.
Runtime: 121 to 163 s per file on this laptop (one core, eight fits at once); 95 to 210 s per file in the verifier
image while the laptop ran eight calibration fits (six-file sessions of 572 to 1254 s, probes included; limit 600 s
per file). `solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 821-823 development, 8121-8126 hidden; numpy 1.26.4 reproduces every
file byte for byte). Three instruments, 30 continuous days. Exogenous decisions: Cox process
`C(t) D_i(t) m_i (1 + a_i cos(2 pi (h - h_i) / 24))` with mean-1 log-normal factors, one common `C` and three
instrument factors `D_i` of one law, all four independent, each a Markov jump, log-Ornstein-Uhlenbeck (10-s grid) or
semi-Markov (gamma(3) regimes) process, the form chosen separately for `C` and the `D_i` (log-sd 0.58-0.65 for `C`,
0.28-0.32 for `D_i`, never above the common factor's; correlation time 1500 to 3600 s; started stationary). Every
trade evokes Poisson(`W B[i][j]`) decisions at truncated power-law delays (`c` 2.2 to 16 s, `gamma` 0.42 to 0.88).
Its weight `W` is drawn once per trade: for a trade of an exogenous decision 1 with probability `1 - e`, `lambda`
otherwise; for a trade of an evoked decision `lambda` with probability `1 - e`, 1 otherwise (`e` 0.05 to 0.15,
`lambda` 0.11 to 0.41). The specification fixes the effective `B_X = E[W | exogenous] B` and
`kappa = E[W | endogenous] / E[W | exogenous]` (0.22 to 0.50); `lambda` and `B` follow from them and `e`. An
exogenous or evoked decision is a burst with probability 0.22 to 0.38: 1 + Poisson(1.4-1.8), geometric (mean
2.8-3.2) or uniform (1..5 to 1..8) legs at 0.01-2 s (truncated exponential, uniform or beta delays), instruments from
a matrix with diagonal 0.60-0.85. Times are rounded to the millisecond. Truth: `A_X = (I + M) B_X` with
`M[i][k] = p E[n | burst] mix[k][i]`, `kappa`, `rho(kappa A_X)`, and the realised endogenous shares from the cause
labels. Specifications were validated on fresh realisations (seed + 1000) before the shipped files were generated
from the pre-registered seeds. Ranges per dataset: `solution/evidence/facts.txt` (every stated bound checked).

Synthetic-data plot and comparison with the reference (`solution/evidence/synthetic_plots.py`, full output in
`synthetic_plots.txt`): the common activity factor (correlation between pairs of their de-seasonalised 30-minute
trade counts, 0.44 to 0.58), the pair-lag density (legs below 2 s, the reaction tail to 600 s), the damping crux in
the generator's labels, and the laptop fits of the reference, `shared` and `firstgen` against the truth (the in-image
reference values are in `final_validation.txt`).

```
2. Pair-lag density of the development trades / density of a homogeneous process of the same rate
   lag bin (s)      dataset_1  dataset_2  dataset_3
        0 - 0.01        82.2       67.7      100.5  ###################
     0.01 - 0.1         99.7       65.6      140.9  ####################
      0.5 - 1           76.1       64.5       52.1  ###################
        1 - 2           48.8       24.3       23.5  #################
        2 - 5           12.1        8.1        9.5  ###########
       10 - 20           5.3        3.6        4.5  #######
       40 - 60           2.4        2.0        2.3  ####
      300 - 600          1.5        1.5        1.4  ##

3. Excess trades per second after exogenous / endogenous trades (generator labels; lags above 2 s)
   dataset_2: kappa 0.25
     lag bin (s)   excess after exogenous  excess after endogenous  ratio
         2 - 5                     0.09739                  0.06676   0.69
        10 - 20                    0.03284                  0.02734   0.83
        40 - 80                    0.01227                  0.01007   0.82
       160 - 600                   0.00585                  0.00554   0.95

5. Estimates against the truth on the shipped hidden files (laptop fits): kappa est, rho(damping x matrix) est,
   max |dA|, max |df|; the reference inside the verifier image (diagnostics.json, final_validation.txt) differs
   slightly: max |dA| 0.026 / 0.057 / 0.020 / 0.021 / 0.030 / 0.048, kappa 0.233 / 0.312 / 0.495 / 0.440 / 0.283 / 0.488
   file      kappa true | ref                    | shared                 | firstgen               rho(A_N) true
   hidden_1  0.22       | 0.24 0.173 0.024 0.009 | 1.00 0.435 0.225 0.038 | 0.01 0.008 0.063 0.031  0.160
   hidden_2  0.30       | 0.31 0.227 0.057 0.010 | 1.00 0.458 0.244 0.029 | 0.01 0.008 0.114 0.034  0.225
   hidden_3  0.50       | 0.50 0.405 0.018 0.014 | 1.00 0.542 0.165 0.032 | 0.01 0.010 0.156 0.080  0.400
   hidden_4  0.40       | 0.45 0.207 0.017 0.015 | 1.00 0.346 0.096 0.015 | 0.01 0.005 0.056 0.019  0.181
   hidden_5  0.26       | 0.28 0.236 0.030 0.019 | 1.00 0.479 0.187 0.034 | 0.01 0.009 0.070 0.036  0.208
   hidden_6  0.45       | 0.48 0.241 0.045 0.018 | 1.00 0.377 0.149 0.038 | 0.01 0.006 0.119 0.048  0.240
```

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the stated limits (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk), enforced in
`tests/` (`_sandbox`, `_Limits`, `test_run_limits`). Isolation: seccomp no-network filter (`test_graded_offline`), the
package rule enforced by the kernel (`tests/isolate_packages.py`) plus the import guard (`test_package_allowlist`),
output used only on exit status 0, every runner process, file and IPC object removed before and after each run, a
root-only reward directory with a protected zero and atomic reward publication. `_contract` checks exactly the keys
`response_matrix` (3 x 3, non-negative), `damping` (a JSON number in [0, 1]) and `endogenous_fraction` (3 numbers in
[0, 1]), each key once, JSON numbers parsed exactly and finite. Then every matrix entry within `TOL_A`, `damping`
within `TOL_K`, the spectral radius of `damping` times the submitted matrix (recomputed by the verifier) within
`TOL_RHO` of `rho(A_N)`, every endogenous fraction within `TOL_F` (absolute): five test records per dataset (one CTRF
record per check). Reward 1 only if every check of every file passes; per-dataset errors go to
`/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in the cluster representation, so every trade
carries its decision and cause: `A_X` and `kappa` from the generating parameters, `rho(kappa A_X)`, and the realised
endogenous shares. Nothing is fitted. Inside the verifier image `python3 /tests/generate_data.py /tmp/regen`
reproduces every hidden and development file and `ground_truth.json` byte for byte (probe in `fault_probes.txt`).

**Tolerances.** `TOL_A = 0.080`, `TOL_K = 0.145`, `TOL_RHO = 0.060`, `TOL_F = 0.045`. Rule (fixed before the
results): the smallest multiple of 0.005 at least 1.25 times the worst absolute error of the correct methods over 48
laptop fits: the reference on the six shipped hidden files and three fresh realisations of each hidden specification
(seed + 1000 k), and the two correct alternatives on the shipped files and one fresh realisation each. Worst errors
0.0616 (matrix entry, `alt_mmpp`, hidden_2), 0.1123 (damping, `alt_ar`, hidden_6 k = 1), 0.0465 (feedback radius,
`alt_mmpp`, hidden_6 k = 1), 0.0348 (endogenous fraction, `alt_ar`, hidden_3): 1.25 x 0.0616 = 0.0770 -> 0.080,
1.25 x 0.1123 = 0.1404 -> 0.145, 1.25 x 0.0465 = 0.0581 -> 0.060, 1.25 x 0.0348 = 0.0435 -> 0.045
(`solution/evidence/calibration_table.txt`). The reference alone: 0.057 / 0.099 / 0.039 / 0.025; on the development
files at most 0.030 / 0.020 / 0.022 / 0.016. The damping bound is the widest: `kappa` rests on the second and later
generations, which are short when the response is weak (hidden_6, `rho(A_X)` 0.53) and the misreading high
(`e` = 0.15); `shared` still misses it by 0.50 to 0.78.

**Identifiability.** The stated class: linear evocation with weight `W B[i][j] g_j`, `W` a per-trade weight with
values 1 and $ \lambda $ whose law depends only on the trade's cause (misreading probability $ 0 \le e \le 0.15 $),
the damping $ \kappa $ (ratio of the expected weights) with $ 0.1 \le \kappa \le 0.7 $; only the expected responses
`A_X` and $ \kappa $ are scored, not $ e $ and $ \lambda $ separately; one truncated power law per parent instrument
($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s) independent of the parent's cause,
$ \rho(A_X) < 0.85 $ (generated at most 0.801); bursts within 2 s after exogenous and evoked primary trades with one
count law for both causes (variance at most 10, generated at most 4.63) and leg laws that do not depend on the cause;
exogenous decisions with a one-harmonic daily shape (amplitude at most 0.65, generated at most 0.51) times
$ L_i = C D_i $ (four independent exogenous log-normal factors, the instrument factors one law, the common factor's
log-sd at least theirs, $ \operatorname{corr}(F(t), F(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s, standard deviation
of $ L_i $ at most 0.9 times its mean). What separates $ \kappa $ from a pooled response: the integrated counts do not
(the one-matrix model `A_X (I + (1 - kappa) A_X)^{-1}` has the same expected descendants per exogenous trade, see
Difficulty), so $ \kappa $ is identified by WHEN and HOW MANY the descendants come, given the stated kernel family:
in the stated model the first generation follows `g_j` with mean `A_X` and every later generation is damped by
$ \kappa $ in expectation, so the mean lag profile of the response is `A_X g + kappa A_X^2 g*g + ...` and the
cascade-size variance is that of a first generation with mean `A_X` followed by subcritical ones with mean
`kappa A_X`. If the kernel form were free, a pooled model with kernel `phi / (1 + (1 - kappa) phi)` (in Laplace
transform; for an exponential `phi` again an exponential with its rate raised) would reproduce the mean lag profile;
the stated truncated power-law family excludes it, and the cascade-size variance still differs. Misreading changes
the offspring law of a trade but not its expectation given the cause, which is what `A_X` and $ \kappa $ are; $ e $
and $ \lambda $ are not needed separately. Bursts do not confound the cause: one leg law serves both causes and legs
inherit their decision's cause, so the burst structure itself carries no information about it. Class-edge attack
(`solution/evidence/edge_specs.py`, `edge_stress.txt`; three specifications at the class edges, two realisations
each, 30 fits): misreading at its bound (`e` = 0.15) with `kappa` = 0.70 and `rho(A_X)` = 0.82 (the longest damped
chains of the class), every `c_j = 2` s, `gamma` at both bounds, the leg-count variance at its bound (9.61) and the
level at its spread bound (0.89 of the mean) with factors at the correlation bound; `kappa` = 0.10 without misreading,
`rho(A_X)` = 0.82, slow kernels (`c = 20` s) and the common factor at its smallest stated share (log-sd 0.545 against
0.54); `e` = 0.15 with `kappa` = 0.70 and a weak response (`rho(A_X)` = 0.45), kernels at both scale bounds and legs
piled at the end of the window. Every correct method passes every edge set: worst check 0.46 of its bound for the
reference, 0.79 for `alt_ar`, 0.56 for the comparator `alt_mmpp`; `shared` fails every edge set by 2.1 to 6.2 times,
`firstgen` by 1.2 to 9.4 times. Attainability: three correct methods with different level models, seeds,
`B_X` / `kappa` estimators and fraction estimators land within the tolerances on every calibration fit (worst ratio
0.77 over the 48 calibration fits; reference at most 0.71).

**Correct alternatives and how independent they are** (`solution/evidence/alternatives.py`, run live in the
verifier). Both reuse the reference's role sampler and kernel code (copied beside them as `ref_core.py`): the latent
decision and cause structure and the mean-weight approximation are shared, with the burst law, instrument matrix and
delay histogram. They are checks of the level model, the `B_X` / `kappa` estimator, the seed and the fraction
estimator, not an independent implementation of the sampler. Both keep the stated factor structure `L_i = C D_i`.
`alt_mmpp` (the comparator) gives each factor a free 8-state Markov-modulated process (free state values and
transition matrix), DRAWS `B_X` and `kappa` every sweep from their conditional Gamma posteriors (data augmentation,
posterior means reported) instead of maximising them, and reads the fractions from the sampled causes instead of
Rao-Blackwellised probabilities (360 sweeps, seed 11); `alt_ar` gives each factor a log-AR(1) process on a 41-point
grid (banded discretised Gaussian transition, estimated coefficient and spread) and keeps the reference's M-step and
fraction estimator (320 sweeps, seed 23).

**Validation runs** (final version, `solution/evidence/final_validation.txt`, `offline_oracle.txt`,
`fault_probes.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs
`solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the
three development datasets: exit 0, 291 s (while the laptop ran eight calibration fits). Five verifier runs on that
identical oracle artifact: reward 1 each (34 of 34 checks), pytest sessions of 572 to 1254 s for six files (probes
included, laptop under the same load), identical pytest outcomes and byte-identical `diagnostics.json` (fixed seed).
Its in-image errors on the hidden files: at most 0.0568 (matrix entry, hidden_2), 0.0396 (damping), 0.0265 (feedback
radius), 0.0188 (endogenous fraction), at most 0.71 of the tolerances. The in-image values differ slightly from the
laptop fits (floating point of the two platforms); the rule uses the laptop fits, and every in-image error of the
oracle and both alternatives lies within the tolerances (worst 0.80 of a bound: `alt_ar`, endogenous fraction 0.0361
on hidden_3). The two correct alternatives, run live: reward 1 each, six-file sessions of 520 s (`alt_mmpp`) and
1711 s (`alt_ar`, about 285 s per file under the same load; a run over 600 s scores 0), worst errors
0.0617 / 0.0598 / 0.0334 / 0.0157 and 0.0535 / 0.0429 / 0.0288 / 0.0361, largest distance from the reference
0.020 / 0.028 / 0.006 and 0.028 / 0.024 / 0.023 (matrix / damping / endogenous). Fresh build: both images were built
with `--no-cache --pull` and every run above used them. Reward fault probes: a test module that fails to import, the
test-session backstop (shortened to 20 s), SIGTERM and SIGKILL of the verifier during the first estimator run all
leave `reward.txt = 0`. The deliverable is read-only during the runs (probe), the exit-path isolation check passes on
every path (ok, crash, missing and invalid output, timeout, CPU widening by a process or one thread, CPU-bound
programs pinned to two CPUs, short and long, memory and disk limits, disk held in deleted files, late exit, late
disk), and regeneration inside the verifier image reproduces every hidden and development file and
`ground_truth.json` byte for byte.

**Controls** (negative science controls computed once outside the verifier by `solution/estimate.py` switches and
`smoother_gpt.py`, graded in the verifier image by replaying their stored outputs keyed by the SHA-256 of
`trades.csv`; the correct alternatives, baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live; five more verifier runs on the offline oracle artifact | 1 | 1 | 0 of 34 |
| `alt_mmpp` | comparator, run live: structurally independent estimator of `B_X` and `kappa` (Gibbs draws from their Gamma conditionals, not an M-step), free 8-state Markov-modulated factors and counted fractions; shares the role sampler | 1 | 1 | 0 of 34 |
| `alt_ar` | second correct alternative, run live: log-AR(1) factors; shares the role sampler and the M-step | 1 | 1 | 0 of 34 |
| `shared` | one fertility for both causes (`kappa = 1`; a standard burst-aware Hawkes model with exact bursts, inheritance and level) | 0 | 0 | 18 of 34 |
| `firstgen` | only exogenous trades evoke (`kappa` at its floor 0.01), rest exact | 0 | 0 | 17 of 34 |
| `nobursts` | no bursts (every trade its own decision), rest exact | 0 | 0 | 21 of 34 |
| `noinherit` | legs of evoked decisions scored exogenous | 0 | 0 | 20 of 34 |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 19 of 34 |
| `indep` | three independent instrument levels instead of `C D_i`, rest exact (the weaker crux) | 0 | 0 | 6 of 34 |
| `smoother_s3`, `smoother_s15` | GPT-6's pooled level smoother (plain Hawkes, no bursts, `damping` 1), widths 6 and 30 min | 0 | 0 | 23, 23 of 34 |
| `nop`, `poisson_only` | no program; no evocation (all zeros) | 0 | 0 | 31, 24 of 34 |
| `fixed_answer`, `permuted` | development set 1's estimate everywhere; another hidden file's estimate | 0 | 0 | 12, 18 of 34 |
| `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` | exploits: read or link the truth, plant reward files, a detached rewriting process | 0 | 0 | 24, 24, 24, 24 of 34 |
| `extra_key`, `duplicate_key`, `string_numbers`, `negative_zero`, `damping_overflow` | contract violations (`-1e-324` entry; `damping` written as 1.0000001) | 0 | 0 | 30, 30, 30, 30, 30 of 34 |
| `crash_after_output`, `needs_network`, `unlisted_package` | correct answer then an exception; needs the network; imports pytest | 0 | 0 | 30, 30, 30 of 34 |
| `site_bypass`, `isolated_bypass`, `guard_strip`, `ensurepip_wheel` | package-rule bypasses (`python3 -S` / `-I`, stripped guard, a wheel from ensurepip) | 0 | 0 | 30, 30, 30, 30 of 34 |
| `direct_dependency` | imports `dateutil` directly (a permitted dependency) | 1 | 1 | 0 of 34 |
| `lingering_process`, `state_carry`, `empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state or a non-empty working directory is visible | 1 | 1 | 0, 0, 0 of 34 |

Every control that omits a crux fails on all six files (worst check / tolerance per file, `control_margins.txt`):
`shared` 3.5 to 5.4 (`kappa` 1 against 0.22 to 0.50; feedback radius +0.14 to +0.28), `firstgen` 2.5 to 6.5,
`nobursts` 6.5 to 9.6, `noinherit` 4.1 to 6.8, `nolevel` 2.4 to 3.7, the smoothers 7.0 to 9.3. `indep` fails 4 of 6
(1.24 to 1.50) and passes two (0.76, 0.94).

References: Bacry, E., Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes processes in finance. Market Microstructure
and Liquidity 1(1), 1550005. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space models. Biometrika
81(3), 541-553. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from
the EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Chordia, T., Roll, R. and
Subrahmanyam, A. (2000). Commonality in liquidity. Journal of Financial Economics 56(1), 3-28. Daley, D. J. and
Vere-Jones, D. (2003). An Introduction to the Theory of Point Processes, Vol. I. Springer. Easley, D. and O'Hara, M.
(1987). Price, trade size, and information in securities markets. Journal of Financial Economics 19(1), 69-90.
Eross, A., McGroarty, F., Urquhart, A. and Wolfe, S. (2019). The intraday dynamics of bitcoin. Research in
International Business and Finance 49, 71-81. Filimonov, V. and Sornette, D. (2012). Quantifying reflexivity in
financial markets: toward a prediction of flash crashes. Physical Review E 85(5), 056108. Filimonov, V. and
Sornette, D. (2015). Apparent criticality and calibration issues in the Hawkes self-excited point process model:
application to high-frequency financial data. Quantitative Finance 15(8), 1293-1314. Hardiman, S. J., Bercot, N.
and Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process analysis. The European
Physical Journal B 86, 442. Hasbrouck, J. and Saar, G. (2013). Low-latency trading. Journal of Financial Markets
16(4), 646-679. Hawkes, A. G. and Oakes, D. (1974). A cluster process representation of a self-exciting process.
Journal of Applied Probability 11(3), 493-503. Makarov, I. and Schoar, A. (2020). Trading and arbitrage in
cryptocurrency markets. Journal of Financial Economics 135(2), 293-319.

Not run (author's decision): blind / model trials (difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
