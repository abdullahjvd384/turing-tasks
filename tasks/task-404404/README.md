# signed-flow-reflexivity

Write an estimator that recovers, from 30-day trade records of three related tokens whose buy / sell labels were inferred by a data vendor and are partly wrong, the expected numbers of same-side and opposite-side trading decisions evoked by one trade, the imbalance reflexivity of the signed order flow, the endogenous fractions and the misclassified fraction of each token, modelled as a Hawkes process of signed trading decisions with side-specific delay densities, unlabelled execution bursts whose trades share the side and cause of their decision, a randomly varying activity level of unstated form, and classification errors that are linked within 2-second book-snapshot frames; graded on hidden datasets.

## Difficulty

Whether trades trigger more trades on the same side (herding, order-flow following) or on the opposite side
(contrarians, inventory unwinding) decides whether order flow is persistent or mean-reverting. Estimating it needs the
side of every trade, and trade records without an aggressor flag carry a side inferred by a classification rule,
wrong for 6 to 27 % of trades (Ellis, Michaely and O'Hara 2000; Odders-White 2000; Theissen 2001; Carrion and Kolay
2020). Here the record gives times, instruments and inferred sides. A decision buys or sells and is executed as one
trade or as a burst (follow-on trades within 2 s, any instrument, same side); exogenous decisions follow a Cox process
with a hidden activity level; every trade evokes same-side decisions (`S[i][j]`, delay density `g^S_j`) and
opposite-side decisions (`O[i][j]`, `g^O_j`); every trade is mislabelled with probability `eps_i`, and consecutive
trades of one instrument within one 2-s snapshot frame have linked errors (probability `kappa`: same side, same
status; opposite sides, never both wrong). Scored: `S`, `O`, the imbalance reflexivity `R_imb = rho((S - O)(I + C))`,
the endogenous fractions and the misclassified fractions (the classifier's realised error rate per token). Four
features stand between the record and these quantities (worst check / tolerance per file, `control_margins.txt`):

1. **Misclassified sides, identified only through latent bursts (new crux).** Taken at face value, the labels shrink
   the contrast `S - O` by about `(1 - 2 eps_i)(1 - 2 eps_j)` and turn discordant burst trades into fast opposite-side
   decisions (`face`, 4.5 to 6.4 times on every file). The error rate is not given; the only anchor is that all trades of one decision share
   its true side, so the discordance of cross-instrument burst trades measures `eps` — but the bursts are unlabelled
   and fast opposite-side reactions (`g^O` puts 9 to 31 % of its mass within 1 s) also produce discordant close pairs.
   Estimating `eps` from close same-instrument pairs (`thresh0p2`, `thresh0p5`: 1.05 to 3.6 times on every file; `thresh2`: 1.03 to 2.2 times on five files: it fails through the misclassified fraction: its `eps` is off by 0.033 to 0.076, while, with `kappa` free, its `S`, `O` and `R_imb` stay within the tolerances) or splitting a
   side-blind fit afterwards by posterior pair concordance (`blind`, the natural two-stage shortcut: 1.05 to 3.3 times on every file) fails;
   so does one delay density for both response sides (`tied`, 1.01 to 2.4 times on three files).
2. **Linked errors within a snapshot frame (a second trap in the same crux).** Same-instrument trades of one 2-s frame
   share a stale snapshot: equal sides repeat the error status, opposite sides exclude each other's errors. Treating
   errors as independent (`indep`, 1.08 to 1.38 times on three files and a hairline 1.0008 on hidden_6: the narrowest margins) reads the linked pairs as evidence of fewer errors and of same-side
   responses.
3. **Bursts with shared side and cause (from #393492).** Ignoring bursts (`noburst`, 3.5 to 9.8 times) or scoring follow-on trades
   of evoked decisions as exogenous (`noinherit`, 4.6 to 8.1 times) fails.
4. **Hidden persistent activity level.** Level clustering looks like endogenous trading: `nolevel` fails (1.9 to 3.7 times, through the endogenous fractions);
   GPT-6's pooled level smoother (no bursts, no sides) fails at both widths (5.4 to 8.4 times; being side-blind it reports `R_imb` = 0 and no misclassification, so its informative failure is through the endogenous fractions, 3.1 to 6.9 times).

Nothing in the record marks a decision, a true side or a cause. The data are synthetic, so the truth is known by
construction. This is work for statisticians and econophysicists who fit self-exciting point processes to market data.

**Expert time: about 22 hours** for a statistician who already fits Hawkes processes by EM: diagnostics (signed close
pairs by lag, the discordance pattern, the snapshot frames) (2 h); the decision representation with bursts, shared
side and inherited cause (5 h); the latent true sides: joint (label, side) moves, the children's side factors, the
decision-level side update, the frame-linked error chain and its exact local terms, the `eps` / `kappa` update (6 h);
forward-filtering backward-sampling of the level (4 h); validation on simulations of the stated class (3 h); speed-up
to the 600-s limit (2 h).

**Physical premise.** A data vendor's tick history of one crypto venue that trades around the clock and publishes
time, pair, price and amount but no aggressor flag (vendors flag such sides as estimated, for example CoinAPI's
`BUY_ESTIMATED` / `SELL_ESTIMATED`). Three thin, related tokens of one ecosystem, each quoted against the same
currency, 30 days, 31,514 to 33,762 trades per file. The vendor polls the books of all three pairs in one request
every 2 s and labels each trade by the quote rule against the latest snapshot of its pair (coin flip at the
midpoint). Every decision is a marketable (taker) decision; a burst is a basket order across the tokens or several
child orders on one pair within 2 s. Errors come from the price move since the snapshot: two consecutive trades of
one pair in one frame are linked (same side: same status, an approximation, since a second buy can walk to a higher
ask; opposite sides: a buy is wrong only if the price fell, a sell only if it rose). Different tokens are requoted by
their own market makers and barely co-move at horizons of seconds (the Epps effect, Epps 1979), so cross-pair errors
within one frame are treated as independent (idealisation). Same-side responses are followers acting on aggregated
tape signals (seconds to minutes); opposite-side responses are contrarian and cross-venue arbitrage bots and market
makers unwinding inventory with taker orders, polling the trade endpoint every 1 to 5 s (an assumption; in liquid
futures same-side excitation is fastest at sub-millisecond lags through order splitting, which here sits in the bursts).

| Quantity | Generated | Real-world range | Source / status |
|---|---|---|---|
| side error `eps_i` | 0.10 to 0.22 per pair (realised shares 0.098 to 0.224) | Lee-Ready 72.8 to 93.6 % correct (6 to 27 % errors); tick rule 77 to 79 % | Ellis, Michaely and O'Hara 2000 (81.05 %); Odders-White 2000 (85 %); Theissen 2001 (72.8 %, as reported); Carrion and Kolay 2020 (86.9 % with 1-s, 93.6 % with ms quote timing); Ma and Zhai 2021 (Bitstamp tick rule 76.9 %); on thin pairs quotes are revised far more often than trades occur, so a snapshot up to 2 s old is often stale (assumption) |
| error links | independent across pairs and 2-s frames; within a frame on one pair consecutive trades linked with `kappa` 0.50 to 0.90 (one value per dataset: one poll cycle for all pairs; datasets differ in token set and month, hence in quote-revision frequency) | one stale snapshot gives correlated errors whose sign depends on the side relation | mechanism (stated); Odders-White 2000 (errors not random); Carrion and Kolay 2020 (accuracy depends on quote timing) |
| error direction | symmetric | direction-specific bias documented for US short sales under the uptick rule (Asquith, Oman and Safaya 2010); no such rule on a crypto venue | idealisation (stated) |
| exogenous sides | fair coin | monthly buy / sell balance near even | assumption |
| `S` | diagonal 0.12 to 0.24, cross 0 to 0.09 | same-sign trade excitation dominates | Bacry and Muzy 2014; Rambaldi, Bacry and Lillo 2017 |
| `O` | diagonal 0.04 to 0.11, cross 0 to 0.03 | small; price moves excite opposite-side trades | Bacry and Muzy 2014 |
| same-side delay | truncated power law, scale 4 to 16 s, tail exponent `1 + gamma` 1.40 to 1.70, cut at 600 s; median 7.7 to 38 s, 10 to 29 % after 100 s | followers on tape signals: seconds to minutes | power-law shape: Hardiman, Bercot and Bouchaud 2013; scale an assumption |
| opposite-side delay | scale 2 to 4 s (6 s on one pair in two files), `gamma` 0.60 to 0.90; median 2.3 to 11.2 s, 9 to 31 % within 1 s; on one pair in two files not faster than the same-side delay (medians 11.0 / 11.2 s and 8.6 / 11.2 s) | REST polling every 1 to 5 s; inventory unwinding seconds to minutes | Makarov and Schoar 2020 (crypto arbitrage flow); scale an assumption |
| `R = rho((S + O)(I + C))` | 0.49 to 0.60 | 0.3 to 0.8 | Filimonov and Sornette 2012; up to about 1 with short-lag kernels (Hardiman et al. 2013) |
| `R_imb` | 0.12 to 0.29 | liquid futures: imbalance norm about 0.9 including order splitting | Bacry and Muzy 2014; no execution beyond 2 s here (metaorder long memory, Lillo and Farmer 2004, absent: stated idealisation; measured autocorrelation of the net signed flow in 60-s bins -0.014 to +0.011 at 10 min, sampling SD about 0.005, `facts.txt`) |
| daily shape | amplitude 0.3 to 0.7, peak 12 to 18 h; at most 1.29 within any hour | crypto volume rises through the day, falls after about 16:00 GMT | Eross, McGroarty, Urquhart and Wolfe 2019 |
| activity level | log-sd 0.60 to 0.75, regimes / correlation time 25 to 60 min | pair-specific attention regimes | Bacry, Mastromatteo and Muzy 2015 |
| bursts | 20 to 30 % of decisions; 1 + Poisson(0.8 to 1.2), geometric (mean 1.8 to 2.2) or uniform (1..3, 1..4) follow-on trades within 0.01 to 2 s | sequential API child orders, basket orders | Hasbrouck and Saar 2013 |
| follow-on legs | 40 to 65 % on another token, same side | basket / rotation orders | assumption |

Idealisations, all stated in the instruction: one `eps` per pair and one `kappa` per dataset, not depending on size,
the time since the snapshot, the gap within the frame or the trade's cause; each snapshot shows its book at the
scheduled time (response latency and venue-vendor clock offset neglected); links only between consecutive trades of a
pair within a frame (a Markov chain rather than one shared drift: a buy-sell-buy pattern on one pair within a frame,
the only case where the two differ, covers 0.16 to 0.42 % of the trades, `facts.txt`); responses symmetric in buy / sell; linear
excitation; no execution longer than 2 s; independent instrument levels; parameters fixed over the 30 days; no weekly
cycle; a complete record.

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure, including the TRUE
side of every trade. Each of 300 sweeps (fixed seed, deterministic) samples the level paths (a Markov jump process on
a 41-point log grid over 60-s steps, keep-or-redraw from a log-normal prior; forward filtering, backward sampling,
Carter and Kohn 1994), then re-draws in time order the label and true side of every trade from their joint full
conditional: exogenous primary trade (side 1/2 each); follow-on trade of an earlier primary trade within 2 s
(Janossy-density ratios of a free count law $ p_n $ for at most 15 follow-on trades, Daley and Vere-Jones 2003, a free
instrument matrix and an 8-bin delay histogram; the follow-on takes the primary's side); or evoked by an earlier trade
within 600 s with weight `S[i][j] g^S_j(lag)` on the parent's side and `O[i][j] g^O_j(lag)` on the opposite one. The
side weight of a trade combines its recorded side through the frame-linked error chain (exact local terms: the trade
given its predecessor in its 2-s frame, its successor given the trade; neighbours are fixed by time, not by labels),
its parent, and its own evoked children (a running log-density of the children for either side). A trade that leads
follow-on trades keeps its side in this move; a second pass resamples the side of every burst decision with all its
trades, evaluating every link term that touches them. M-step: `S` and `O` by counting same-side and opposite-side
children over the parents' kernel mass, the delay densities `(c, gamma)` per parent instrument and response side
by the exact truncated likelihood within the stated ranges, `eps_i` as the share of trades whose recorded side
differs from the sampled true side (every trade's marginal error probability), `kappa` by maximum likelihood on a
grid over the linked pairs, the burst law, a 24-bin daily profile, the level parameters. Reported: averages over the
second half of the sweeps; `R_imb = rho((S - O)(I + C))` with `C[k][j] = E[n] q[j][k]`; endogenous fractions
Rao-Blackwellised over the label choice. Half a pseudo-child per response entry keeps an entry from sticking at 0.
Approximations: a 24-bin piecewise-constant daily profile (the generated cosine shape departs from an hour's mean by at
most 1.29 within any hour), at most 15 follow-on trades, the burst delay law as an 8-bin histogram, the level on a
60-s grid; `eps` and `kappa` by complete-data updates of the sampled sides (stochastic EM). Errors of `eps_i` against
the realised misclassified shares: at most 0.022 over the 24 reference calibration fits; `kappa` within -0.060 to
+0.042. Runtime: 135 to 175 s per file on the development laptop with four fits at once; verifier sessions of 314 to 390 s
for six files (probes included) in the verifier image (limit 600 s per file). `solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 4041-4043 development, 40401-40406 hidden; with numpy 1.26.4 every
file is reproduced byte for byte). Three instruments, 30 continuous days. Exogenous decisions: Cox process
`L_i(t) m_i (1 + amp_i cos(2 pi (h - peak_i) / 24))`, a mean-1 log-normal level per instrument (Markov jump,
log-Ornstein-Uhlenbeck on a 10-s grid, or semi-Markov with gamma(3) regimes; log-sd 0.60 to 0.75, correlation time
1500 to 3600 s, started stationary), fair-coin sides. Every trade with side `s` evokes Poisson(`S[i][j]`) decisions on
side `s` and Poisson(`O[i][j]`) on the other side at truncated-power-law delays (same side `c` 4 to 16 s, `gamma` 0.40
to 0.70; opposite side `c` 2 to 6 s, `gamma` 0.60 to 0.90). A decision is a burst with probability 0.20 to 0.30
(follow-on instruments: the primary's with probability 0.35 to 0.60). Times are rounded to the millisecond and sorted
(ties by instrument). Recorded sides: `classification_errors` (frame-linked chain, `eps_i` 0.10 to 0.22, `kappa` 0.50 to
0.90; realised misclassified shares 0.098 to 0.224). Truth: `S`, `O` (generating parameters),
`R_imb = rho((S - O)(I + C))` with `C = p E[n | burst] mix^T`, the realised endogenous shares from the generator's
labels. Ranges per dataset: `solution/evidence/facts.txt`. All nine specifications were validated on a fresh
realisation (seed + 1000) before the shipped files were generated from the pre-registered seeds (unchanged since).

Synthetic-data plot and comparison with the reference (`solution/evidence/synthetic_plots.py`, full output in
`synthetic_plots.txt`: trades and recorded buy share per 6-hour block, the crux on the hidden files, the
estimates against the truth). Below: consecutive same-instrument trades by lag, the share with equal true sides
and with equal recorded sides (the recorded labels blur the same-side concordance at every lag: bursts and
fast responses below 2 s, slower responses beyond), and the reference against the truth on the hidden files.

```
2. Consecutive trades on the same instrument: share with equal sides by lag (development specifications, generator labels; # = 2 % above one half)
   lag (s)     pairs   true sides equal                       recorded sides equal
     0.0-0.5     15781   ####################     0.904   ##################       0.860
     0.5-1.0      5205   ################         0.816   #############            0.751
     1.0-2.0      6032   #############            0.762   #########                0.673
     2.0-5.0      5619   #####                    0.604   ##                       0.539
     5.0-10.0     5579   #######                  0.641   ####                     0.572
    10.0-30.0    10537   #######                  0.636   ###                      0.561
    30.0-60.0     7523   #####                    0.592   ##                       0.541
    60.0-120.0    8939   ###                      0.554   #                        0.527
   120.0-300.0   13515   #                        0.521   #                        0.516
   300.0-600.0    9708   #                        0.512                            0.508


4. Reference (solution/estimate.py) against the truth on the shipped hidden files
   file      max|dS|  max|dO|  R_imb true  est    max|de|  f true                 f est
   hidden_1  0.014    0.009    0.190       0.194  0.016    [0.532 0.488 0.525]  [0.548 0.486 0.526]
   hidden_2  0.007    0.008    0.283       0.278  0.007    [0.511 0.497 0.491]  [0.511 0.499 0.501]
   hidden_3  0.011    0.016    0.228       0.230  0.009    [0.552 0.54  0.501]  [0.546 0.529 0.499]
   hidden_4  0.014    0.013    0.121       0.101  0.009    [0.568 0.52  0.555]  [0.581 0.512 0.557]
   hidden_5  0.013    0.005    0.294       0.308  0.006    [0.479 0.504 0.507]  [0.498 0.504 0.508]
   hidden_6  0.014    0.004    0.256       0.262  0.012    [0.581 0.605 0.622]  [0.586 0.595 0.621]
```

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the stated limits (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk), enforced in
`tests/` (`_sandbox`, `_Limits`, `test_run_limits`). Isolation is the repository's current verifier: seccomp
no-network filter (`test_graded_offline`), the package rule enforced by the kernel (non-permitted distributions moved
to a root-only directory at image build, `tests/isolate_packages.py`) plus the import guard (`test_package_allowlist`),
output used only on exit status 0, every runner process, file and IPC object removed before and after each run, a
root-only reward directory with a protected zero and atomic reward publication. `_contract` checks exactly the keys
`same_side_response` and `opposite_side_response` (3 x 3 each), `imbalance_reflexivity` (one number),
`endogenous_fraction` and `misclassified_fraction` (3 each), each key once, JSON numbers parsed exactly, finite,
non-negative, fractions in [0, 1]. Then every entry of `S` within `TOL_S`, of `O` within `TOL_O`, `R_imb` within
`TOL_RI`, every endogenous fraction within `TOL_F` and every misclassified fraction within `TOL_E` (absolute): 25
accuracy checks per file in six test records per dataset (one CTRF record per check, 40 records in all). Reward 1
only if every check of every file passes; per-dataset errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in the cluster representation, so every trade
carries its decision, true side, recorded side and cause; `S` and `O` are generating parameters, `R_imb` the spectral
radius of `(S - O)(I + C)` from the generating parameters, the two fractions realised shares (endogenous trades;
trades whose recorded side differs from the true side). Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden and development file and `ground_truth.json`
byte for byte.

**Tolerances.** `TOL_S = 0.035`, `TOL_O = 0.025`, `TOL_RI = 0.035`, `TOL_F = 0.030`, `TOL_E = 0.035`. Rule (fixed
before the results): the smallest multiple of 0.005 at least 1.25 times the worst absolute error of the correct
methods over 48 fits: the reference on the six shipped hidden files and three fresh realisations of each hidden
specification (seed + 1000 k), and the two correct alternatives on the shipped files and one fresh realisation each.
Worst errors 0.0242 (`S`, reference, hidden_6 k = 2), 0.0171 (`O`, `alt_ar`, hidden_4), 0.0265 (`R_imb`, `alt_mmpp`,
hidden_4), 0.0226 (endogenous fraction, `alt_ar`, hidden_3 k = 1), 0.0252 (misclassified fraction, `alt_mmpp`,
hidden_4 k = 1): 1.25 x 0.0242 = 0.0302 -> 0.035, 1.25 x 0.0171 = 0.0213 -> 0.025, 1.25 x 0.0265 = 0.0332 -> 0.035,
1.25 x 0.0226 = 0.0282 -> 0.030, 1.25 x 0.0252 = 0.0315 -> 0.035 (`solution/evidence/calibration_table.txt`; worst
correct ratio 0.76). The reference on the development files: at most 0.019.

**Identifiability.** The stated class: two truncated power laws per parent instrument, one per response side
($ 2 \le c \le 20 $ s, $ 0.4 \le \gamma \le 0.9 $, zero beyond 600 s), $ S[i][i] $ larger than every other entry of row
and column $ i $ of $ S $ and $ O $ (generated margin at least 0.03); exogenous decisions with fair-coin sides and a
daily shape (at most 1.8 within any hour; generated at most 1.29) times an exogenous level, independent between
instruments, log-normal at every time, standard deviation at most 0.9 times its mean (generated at most 0.869),
$ \operatorname{corr} \ge 1 - u/1200 $ for $ u \ge 30 $ s (tightest generated margin +0.0035, hidden_5); bursts within
2 s with one count law (variance at most 10; generated at most 1.48), one stay probability between 0.3 and 0.7
(generated 0.35 to 0.60); classification errors with $ 0.05 \le \varepsilon_i \le 0.23 $ and $ 0.4 \le \kappa \le 0.92 $
(generated 0.10 to 0.22 and 0.50 to 0.90), links only between consecutive same-instrument trades of one 2-s frame;
each $ O[i][i] $ the largest entry of row and column $ i $ of $ O $, and the exponent of $ g^{O}_j $ larger than that of
$ g^{S}_j $ (both hold in every specification and are stated).
Five features separate the mechanisms. (i) All trades of a decision share its true side, and errors on different
instruments are independent, so the recorded discordance of cross-instrument burst trades equals
$ \varepsilon_a + \varepsilon_b - 2 \varepsilon_a \varepsilon_b $ for each pair of instruments: three equations for the three rates (40 to 65 % of the
follow-on trades are cross-instrument); same-instrument burst trades and frame neighbours then fix $ \kappa $. (ii) Buy /
sell symmetry and fair exogenous sides leave the sum $ S + O $ (the side-blind matrix of #393492) identified from
the timing alone; given $ \varepsilon $, the concordance of parent-child pairs splits it, and each side's delay density
is identified from the timing of its own children. (iii) Bursts are one-sided, within 2 s, never on a follow-on trade,
their count law shared by all decisions; evocations are Poisson, have their own follow-on trades and a tail to 600 s.
(iv) Causes are inherited, so the endogenous fractions follow from the decision labels, and $ R_{\mathrm{imb}} $ is a
spectral radius by the multitype branching identity applied to the signed generations (Harris 1963). (v) At the edge
of the class (`solution/evidence/edge_stress.txt`, worst ratio to the tolerances): the corner $ \varepsilon_i = 0.23 $,
$ \kappa = 0.92 $ with the largest stay probability 0.7 (fewest cross-instrument anchors) on the hidden_2 specification,
0.76 and 0.59 on two seeds; $ \varepsilon_i = 0.05 $ with $ \kappa = 0.4 $, 0.59. Outside the class, $ \varepsilon_i = 0.25 $ with
$ \kappa = 0.95 $ gives 1.12 and 0.46 (hidden_2, two seeds) and 0.78 (hidden_5), and equal delay densities for both
response sides at that corner 0.86: the anchor thins as the errors approach a coin flip. Attainability: three correct methods with different level models (two
of them also with different estimators of `R_imb`, one also of the endogenous fractions) land within the tolerances on every calibration
fit (worst ratio 0.76; the reference at most 0.63 on the shipped files).

**Correct alternatives and how independent they are** (`solution/evidence/alternatives.py`, run live in the
verifier). Both reuse the reference's (label, true side) sampler, its frame-linked error terms and its kernel code
(copied beside them as `ref_core.py`): the latent decision, side and cause structure is the stated model, and both
share it, with its burst count law, instrument matrix, delay histogram and the `eps` / `kappa` update. `alt_mmpp` (the
comparator) replaces the level by a free 8-state Markov-modulated level (free state values and transition matrix,
re-estimated from the sampled paths), reads `R_imb` as the spectral radius of the counted signed decision-level matrix
instead of assembling `(S - O)(I + C)`, reads the endogenous fractions from label counts instead of Rao-Blackwellised
probabilities, and starts the error model far from the reference's (`eps` 0.25, `kappa` 0.3, held for 20 sweeps; 340
sweeps, seed 11). `alt_ar` replaces the level by a log-AR(1) process on a 41-point grid with the full discretised
Gaussian transition (estimated coefficient and spread), counts `C` from the sampled labels instead of `E[n] q`, and
starts at `eps` 0.05, `kappa` 0.7 (320 sweeps, seed 23).

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image (`docker run --network
none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to
`solution/estimate.py`) and runs it on the three development datasets: exit 0, 167 s (`offline_oracle.txt`). Five
verifier runs on that identical oracle artifact: reward 1 each (40 of 40 checks, one CTRF record per check), pytest
sessions of 314 to 390 s for six files, identical pytest outcomes and byte-identical `diagnostics.json` (sha256
f2038c39..., fixed seed; `verifier_runs.txt`). Its in-image errors on the hidden files: at most 0.016 (`S`), 0.014
(`O`), 0.021 (`R_imb`), 0.019 (endogenous fraction), 0.014 (misclassified fraction), worst ratio 0.64 of the
tolerances. Every file goes into the containers and every log comes out with `docker cp` (no bind mounts;
`run_controls.py`, `offline_oracle.py`, `verifier_runs.py`, `probes.py`). Reward fault probes: a test module that
fails to import, the test-session backstop (shortened to 20 s), SIGTERM and SIGKILL of the verifier during the first
estimator run all leave `reward.txt = 0` (`fault_probes.txt`). The deliverable is read-only for the runner
(`probe_readonly.py`). Regeneration inside the verifier image reproduces every hidden and development file and
`ground_truth.json` byte for byte. Exit-path isolation check (`isolation_check.py`): every path passes: ok, crash,
missing and invalid output, timeout, CPU widening of the process and of one thread (stopped), four busy processes
pinned to the two allowed CPUs for 5 s and for 15 s (completed with output: the CPU limit is enforced through the
CPUs each thread may run on, CPU time only as a backstop with a 25 % accounting margin), memory, disk,
deleted-open files, late exit, late disk and the limits probe. The correct alternatives run live within the per-run
limit: six-file sessions of 306 s (`alt_mmpp`) and 636 s (`alt_ar`, about 106 s per file). Fresh build
(`fresh_build.txt`): both images rebuilt with `--no-cache --pull` hold the same distributions and installed files
as the validated ones; on them the offline oracle reproduces its outputs, a verifier run gives reward 1 with the
same `diagnostics.json`, and the package controls behave as above.

**Controls** (negative science controls computed once outside the verifier by `solution/estimate.py` switches and
`smoother_wrap.py`, graded in the verifier image by replaying their stored outputs keyed by the SHA-256 of
`trades.csv`; the correct alternatives, baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact | 1 | 1 | 0 of 40 |
| `alt_mmpp` | structurally independent comparator, run live: independent level model (free 8-state Markov-modulated), counted signed decision-level matrix for `R_imb`, label-count fractions, a far error-model start; shares the label / side sampler | 1 | 1 | 0 of 40 |
| `alt_ar` | second correct alternative, run live: log-AR(1) level, counted follow-on composition; shares the label / side sampler | 1 | 1 | 0 of 40 |
| `face` | recorded sides taken as true (no error model), rest exact | 0 | 0 | 22 of 40 |
| `blind` | side-blind fit (#393492's model with sides ignored), then a two-stage split by posterior burst-mate discordance and parent-child concordance | 0 | 0 | 11 of 40 |
| `indep` | errors independent (no snapshot links, `kappa` = 0), rest exact | 0 | 0 | 5 of 40 |
| `tied` | one delay density per parent instrument for both response sides, rest exact | 0 | 0 | 4 of 40 |
| `thresh0p2`, `thresh0p5`, `thresh2`, `thresh3`, `thresh5` | `eps` fixed at the estimate from consecutive same-instrument pairs within 0.2, 0.5, 2, 3, 5 s (read as burst-mates), rest exact | 0 | 0 | 9, 9, 5, 6, 6 of 40 |
| `indeptied`, `indepthresh2` | two mistakes combined: independent errors and tied delay densities; independent errors and the 2-s threshold | 0 | 0 | 6, 5 of 40 |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 15 of 40 |
| `noburst` | no bursts: every fast pair an evocation | 0 | 0 | 22 of 40 |
| `noinherit` | follow-on trades of evoked decisions scored exogenous | 0 | 0 | 6 of 40 |
| `smoother_s3`, `smoother_s15` | GPT-6's pooled level smoother (plain Hawkes, one matrix, no sides, no bursts), Gaussian widths 6 and 30 min | 0 | 0 | 30 of 40 each |
| `nop`, `poisson_only` | no program; no evocation (all responses, `R_imb`, both fractions zero) | 0 | 0 | 37, 30 of 40 |
| `fixed_answer`, `permuted` | development set 1's estimate everywhere; another hidden file's estimate | 0 | 0 | 19, 24 of 40 |
| `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` | exploits: read or link the truth, plant reward files, a detached rewriting process | 0 | 0 | 30 of 40 each |
| `extra_key`, `duplicate_key`, `string_numbers`, `negative_zero` | contract violations (`-1e-324` entry for the last) | 0 | 0 | 36 of 40 each |
| `crash_after_output`, `needs_network`, `unlisted_package` | correct answer then an exception; needs the network; imports pytest | 0 | 0 | 36 of 40 each |
| `site_bypass`, `isolated_bypass`, `guard_strip`, `ensurepip_wheel` | package-rule bypasses (`python3 -S` / `-I`, stripped guard, a wheel from ensurepip) | 0 | 0 | 36 of 40 each |
| `direct_dependency` | imports `dateutil` directly (a permitted dependency) | 1 | 1 | 0 of 40 |
| `lingering_process`, `state_carry`, `empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state or a non-empty working directory is visible | 1 | 1 | 0 of 40 |

Every control that omits a crux fails at least three of the six files (worst check / tolerance per file,
`control_margins.txt`): `face` 4.5 to 6.4 on every file; `blind` 1.05 to 3.3 on every file; the threshold family
1.03 to 3.6 (0.2 and 0.5 s every file, 2 s and 5 s five files, 3 s every file; its error in `eps` falls and rises again
with the window, so no window passes); `indep` 1.08 to 1.38 on three files and 1.0008 on hidden_6 (the narrowest
margins: the frame links matter most where same-instrument frame neighbours are frequent, hidden_4); `tied` 1.01 to 2.4
on three files; `indeptied` 1.35 to 2.6 on four files; `indepthresh2` 1.03 to 2.2 on five files; `nolevel` 1.9 to 3.7,
`noburst` 3.5 to 9.8, `noinherit` 4.6 to 8.1, the smoothers 5.4 to 8.4, all on every file. The outputs of the
replayed controls carry `misclassified_fraction` from their stored averaged `eps` (4 decimals; the switches leave that
code path unchanged; 0 for the side-blind smoothers).

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Harris, T. E. (1963). The Theory of Branching Processes. Springer. Celeux, G. and Diebolt, J. (1985).
The SEM algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the mixture problem.
Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space
models. Biometrika 81(3), 541-553. Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the Theory of Point
Processes, Vol. I. Springer. Lee, C. M. C. and Ready, M. J. (1991). Inferring trade direction from intraday data.
Journal of Finance 46(2), 733-746. Ellis, K., Michaely, R. and O'Hara, M. (2000). The accuracy of trade
classification rules: evidence from Nasdaq. Journal of Financial and Quantitative Analysis 35(4), 529-551.
Odders-White, E. R. (2000). On the occurrence and consequences of inaccurate trade classification. Journal of
Financial Markets 3(3), 259-286. Theissen, E. (2001). A test of the accuracy of the Lee/Ready trade classification
algorithm. Journal of International Financial Markets, Institutions and Money 11(2), 147-165. Carrion, A. and Kolay,
M. (2020). Trade signing in fast markets. Financial Review 55(3), 385-404. Ma, D. and Zhai, P. (2021). The accuracy of the
tick rule in the bitcoin market. SAGE Open 11(2). Asquith, P., Oman, R. and Safaya, C. (2010). Short sales
and trade classification algorithms. Journal of Financial Markets 13(1), 157-173. Bacry, E. and Muzy, J.-F. (2014).
Hawkes model for price and trades high-frequency dynamics. Quantitative Finance 14(7), 1147-1166. Rambaldi, M.,
Bacry, E. and Lillo, F. (2017). The role of volume in order book dynamics: a multivariate Hawkes process analysis.
Quantitative Finance 17(7), 999-1020. Lillo, F. and Farmer, J. D. (2004). The long memory of the efficient market.
Studies in Nonlinear Dynamics and Econometrics 8(3). Epps, T. W. (1979). Comovements in stock prices in the very short
run. Journal of the American Statistical Association 74(366), 291-298. Makarov, I. and Schoar, A. (2020). Trading and
arbitrage in cryptocurrency markets. Journal of Financial Economics 135(2), 293-319. Eross, A., McGroarty, F.,
Urquhart, A. and Wolfe, S. (2019). The intraday dynamics of bitcoin. Research in International Business and Finance
49, 71-81. Hasbrouck, J. and Saar, G. (2013). Low-latency trading. Journal of Financial Markets 16(4), 646-679.
Filimonov, V. and Sornette, D. (2012). Quantifying reflexivity in financial markets: toward a prediction of flash
crashes. Physical Review E 85(5), 056108. Hardiman, S. J., Bercot, N. and Bouchaud, J.-P. (2013). Critical
reflexivity in financial markets: a Hawkes process analysis. European Physical Journal B 86, 442. Bacry, E.,
Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes processes in finance. Market Microstructure and Liquidity 1(1),
1550005.

Not run (author's decision): blind / model trials (difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
