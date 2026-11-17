# anticipated-block-reflexivity

Write an estimator that recovers the trade-level branching matrix (reflexivity), the endogenous fractions and the
anticipatory fractions of three instruments from 30-day trade records, in which unlabelled anticipatory trades,
caused by a LATER block decision, precede exogenous blocks by 2 to 60 s, on top of unlabelled execution bursts that
inherit their decision's cause and a randomly varying activity level (a common factor shared by the three instruments
times an instrument factor, forms unstated); graded on hidden datasets.

## Difficulty

How much trading reacts to earlier trading (reflexivity) is read off a mutually exciting (Hawkes) model of trade
times: the spectral radius of its branching matrix and the endogenous share (Filimonov and Sornette 2012; Hardiman
et al. 2013); execution bursts inflate it unless the latent decisions are rebuilt (Filimonov and Sornette 2015;
#393492's crux). Here large outside orders are also traded AHEAD of: the dealers asked to quote a block pre-hedge
before it prints (ESMA 2022, 2023; FX Global Code Principle 11), and traders who see the order coming anticipate it
(Hirschey 2021). Such a trade is caused by a decision that has not happened yet.

1. **Anticipatory trades: a cause in the future (new crux; default attractor and long diagnostic).** An exogenous
   decision executed as a burst (a block) is preceded by a random number of single-trade anticipatory decisions 2 to
   60 s before its first trade. The record is then a Poisson cluster process that is not adapted to its own past:
   no conditional intensity given the past exists, so the intensity likelihood behind every Hawkes fit and package
   does not apply; only the cluster (branching) representation gives a likelihood. A causal model reads each block
   as EVOKED by its anticipatory trade: #393492's own reference (`v393492`) and the reference without anticipation
   (`none`) overstate the spectral radius by +0.06 to +0.21 and fail every file by 1.7 to 5.8 times a bound even without
   the anticipatory check; they cannot produce an anticipatory share at all (worst check 3.6 to 7.2 times its
   bound). Separation rests only on stated facts:
   evoked decisions are never anticipated, and one burst law serves exogenous and evoked decisions, so bursts that
   follow a trade more often than the burst probability allows are anticipated blocks, not reactions. Anticipating
   every burst (`bursts`, also evoked ones: the parent of an evoked burst sits in the window) fails by
   2.5 to 5.6 times. The sampler needs non-local factors: an exogenous single decision that gains its first leg
   becomes a block and pays `r_0`, the probability that a block has no anticipatory trade; dropping that factor, the
   natural normalisation slip (`nocomp`), fails by 3.4 to 6.0 times.
2. **Execution bursts with cause inheritance (from #393492).** Legs of an evoked decision are endogenous, those of
   an exogenous one exogenous; scoring legs as exogenous (`noinherit`) fails by 3.6 to 8.1 times; GPT-6's pooled
   level smoother (no bursts, no anticipation) by 5.3 to 10.2 times at both widths.
3. **A random activity level (weak crux).** Leaving the level out (`nolevel`, daily profile only, rest exact)
   overstates the spectral radius by +0.013 to +0.059 and fails 3 of the 6 files (0.83 to 1.57 times), so it
   scores 0, but by a smaller margin than the cruxes above.

Not cruxes. The level's stated structure `L_i = C D_i` (a factor shared by the three pairs times a pair factor) is
the physical premise, not a source of difficulty: three independent levels instead (`indep`, the v1.0 reference)
read the pairs' slow co-movement partly as cross-excitation (spectral radius up to +0.024) but stay within the bounds
on every file (0.25 to 0.69 times), and so does one level shared by all three (`common`, 0.22 to 0.67). Anticipating
every exogenous decision, single trades too (`exo`), also stays within them (0.37 to 0.76). These are approximations
of the stated model, reported with their margins and not graded as negative controls. Ratios are the worst check
over its bound per hidden file (`solution/evidence/control_margins.txt`). Nothing in the record marks a decision, a leg, an
anticipatory trade or a cause. The data are
synthetic, so the truth is known by construction. This is work for statisticians and econophysicists who fit
self-exciting point processes to market data.

**Expert time: about 22 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics and the
recognition that the anticipation breaks the intensity formulation (3 h); the cluster representation with four
roles, Janossy factors for the unrestricted burst and anticipation counts and the non-local block factor `r_0`
(7 h); forward-filtering backward-sampling of the factor level, common factor and pair factors in turn (4 h); validation on simulations of the stated class
including its edges (6 h); speed-up to the 600-s limit (2 h).

**Physical premise.** One venue that trades around the clock (a crypto-asset venue); the three instruments are one
thin token quoted against three quote assets (e.g. token/USDT, token/USDC, token/BTC), so a block in one pair is
hedged, anticipated and arbitraged mainly in the same pair and partly in the other two. Exogenous decisions are
outside orders; a block is any exogenous decision executed as a burst (two or more trades within 2 s), arranged
through the venue's quote-request (RFQ) facility and printed as its legs. The dealers who were asked to quote see
the request before the block prints and pre-hedge on the venue's order book with small single trades sized to the
top of the book (ESMA 2023 asks that pre-hedging be proportionate); a pre-hedger may split its hedge into several
such trades, each its own decision. Evoked decisions are reactions executed as soon as they are decided, so they
have no quote request and are never anticipated. The three pairs share one token and one venue, so their activity
moves together: the level is a common factor (token news, venue-wide liquidity and volatility) times a pair factor
(liquidity provision in that pair), with no causal link between the pairs' levels beyond the common factor.

| Quantity | Generated (hidden; development in brackets where wider) | Real-world range | Source / status |
|---|---|---|---|
| trades per instrument per day | 311-524 | thin pairs: hundreds to a few thousand per day | assumption (venue choice), as #393492 |
| exogenous decisions | 52 to 117 per instrument per day | tens to hundreds per day for thin pairs | assumption (sets the trade count) |
| daily shape | amplitude 0.3-0.9, peak 12-18 h; at most 1.704 within any hour, 1.094 within any 10 minutes | 24-h activity cycles tied to time zones | Andersen and Bollerslev 1998 |
| activity level | `L_i = C D_i`: common factor (token news, venue-wide liquidity) log-sd 0.40-0.55, instrument factor (pair-specific liquidity) 0.30-0.50; total log-sd 0.57-0.68 (standard deviation 0.61-0.77 of the mean); regimes / correlation time 25-60 min per factor | news and volatility regimes of tens of minutes | Bacry, Mastromatteo and Muzy 2015 |
| cross-pair co-movement of activity | correlation of `log L_i` and `log L_k` 0.39-0.74 (development 0.39-0.74, hidden 0.50-0.71) | trading activity and liquidity co-move across related securities through common factors; same-token pairs share news and the venue's liquidity, so more strongly | Chordia, Roll and Subrahmanyam 2000; Hasbrouck and Seppi 2001; the exact range for same-token pairs an assumption |
| reaction delay | power law, scale 2.2-16 s, tail exponent 1 + gamma = 1.42-1.88, cut at 600 s; median 6.5-17.6 s, 10-27 % within 2 s, 78-85 % within 60 s | power-law kernels from milliseconds to minutes in liquid futures | Hardiman, Bercot and Bouchaud 2013; the slower start (`c >= 2` s) is a thin-market assumption |
| reflexivity (spectral radius of `A`) | 0.299-0.625 | Hawkes endogeneity 0.3-0.9 | Filimonov and Sornette 2012; Hardiman et al. 2013 |
| bursts | probability 0.28-0.40 per decision (0.25); legs: median 2-3, 95th percentile 5-9, 99th 5-13 (geometric and Poisson counts unbounded; above 15 in at most 0.37 % of bursts, hidden_5); 0.01-2 s after the primary; on the primary's pair with probability 0.60-0.85 | algorithmic child-order runs within a second; cross-pair (triangular) legs | Hasbrouck and Saar 2013 ("strategic runs"); cross-pair share an assumption |
| blocks | 14.5-46.7 per instrument per day | RFQ blocks: a small share of decisions, a larger share of volume | assumption |
| anticipatory trades per block | mean 1.5-2.2 (Poisson, geometric or zero-inflated counts); at least 6 in 0.6-10.6 % of blocks, at least 10 in up to 2.4 % (geometric, hidden_2), above 15 in at most 0.24 %; 0.36-0.58 anticipatory trades per trade of a block | several dealers per request, some splitting their hedge | ESMA 2022 call for evidence and 2023 feedback report on pre-hedging; count law an assumption |
| anticipation lead | 2-60 s before the block's first trade (uniform, beta and truncated-exponential shapes; up to 26 % within 2-5 s, hidden_3; up to 34 % within 50-60 s, hidden_4) | quote request to print: seconds to a minute; HFT marketable flow predicts other investors' marketable flow over the next 30 s | Hirschey 2021 (tens-of-seconds horizon); the 2-s floor (request, quote, acceptance, print round trip) and the 60-s cap (the request's time-to-live: nothing anticipates a request not yet sent) are assumptions |
| anticipatory pair | the block's own pair with probability 0.50-0.80, otherwise one of the other two pairs | pre-hedging mostly in the instrument quoted, partly in related instruments | ESMA 2022 |
| anticipatory share of trades | 7.6-18.1 % per instrument | - | consequence of the rows above (assumption) |

Idealisations, all stated in the instruction: every quote request ends in a block (requests without a block and the
unwinding of losing quoters are not modelled); each anticipatory decision is one trade; only exogenous blocks are
anticipated; the anticipation laws do not depend on time, the level, the block's size or its legs; linear evocation
identical for every trade, anticipatory trades included; a level with one common factor (the instrument factors share
one law and are independent of each other and of the common factor); a complete record. At the
record's edges, anticipatory trades that would fall before the start do not occur, and blocks up to 60 s after the
end leave their anticipatory trades inside the record (60 s of 30 days; both stated).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the cluster representation. Each of 400
sweeps (seed 0, deterministic) re-draws in time order the role of every trade from its full conditional: primary
trade of an exogenous decision (rate `L_i(t) phi_i(hour)`); leg of an earlier primary trade within 2 s, through
Janossy-density ratios `(n + 1) p_{n+1} / p_n` of a free count law with at most 15 legs, a free instrument matrix and
an 8-bin delay histogram (Daley and Vere-Jones 2003); primary trade of a decision evoked by an earlier trade within
600 s (`B[i][j] g_j(lag)`, the stated kernel); or anticipatory trade of a later block 2 to 60 s after it, through
`(m + 1) r_{m+1} / r_m` of a free count law with at most 15 anticipatory trades, a free instrument matrix and a 16-bin log-spaced lead histogram (0.47 s wide at the 2-s floor). Non-local factors: a primary single decision pays `p_0` (an anticipatory one does not, it is never a
burst); an exogenous single decision whose first leg arrives becomes a block and pays `r_0`; a block primary with
`m` anticipatory trades carries `r_m` on its exogenous option only, and its last leg cannot leave while it has
anticipatory trades. After the sweep, every pair (burst primary `z`, single trade `x` 2-60 s before it) gets an exact blocked Gibbs update of both roles (`pair_pass`): 'z evoked by x' and 'exogenous block z anticipated by x' are both likely but the single-site path between them passes through 'z exogenous and not anticipated' (weight `r_0`), which traps the sampler at the class edge (kernel scale 2 s, leads near 2 s: without the move the reference misses `a` by 0.05 there). Then the level is sampled as the stated product `C D_i`: each factor a Markov refresh process on a 37-point log grid over 60-s
steps (keep or redraw from a log-normal prior), the three instrument factors given the common one from each instrument's
exogenous primary trades, then the common factor given them from the summed counts (forward filtering, backward
sampling, Carter and Kohn 1994) and the
M-step updates `B` and `(c_j, gamma_j)` (exact truncated likelihood with end-of-record censoring, analytic gradient),
the burst and anticipation laws, a 24-bin daily profile and the level parameters. Reported, averaged over the second
half of the sweeps: `A[i][j]` = evoked primary trades and legs of evoked decisions on `i` whose parent is on `j`,
per unit kernel mass of the `j` trades; the fractions as Rao-Blackwellised role probabilities. Half a pseudo-child
per entry of `B` keeps an entry from sticking at 0 (it moves a true zero by less than 2e-4).
Approximations and their size: at most 15 legs per burst and 15 anticipatory trades per block (exceeded by at most
0.37 % of bursts and 0.24 % of blocks); a 24-bin daily profile (the cosine shape departs from its hourly mean by up
to 29 % within an hour at amplitude 0.9); the level on a 60-s grid; anticipation of blocks in the record's first 60 s
and after its end ignored (60 s of 30 days); windows applied to millisecond-rounded times. The correct alternatives
(below) use other level models, seeds and fraction estimators and agree within the tolerances. Runtime: 225 to 730 s per file on this laptop with 12 fits at once (host and containers together); in the verifier image six-file sessions of 740 to 1000 s, probes included, with five verifier containers at once (under 170 s per file on average; limit 600 s per file).
`solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 70-72 development, 6231-6236 hidden; with numpy 1.26.4 every file is
reproduced byte for byte). Three instruments, 30 continuous days. Exogenous decisions: Cox process `L_i(t) m_i (1 +
amp_i cos(2 pi (h - peak_i) / 24))` with a mean-1 log-normal level `L_i = C D_i`: one common factor `C` and three
instrument factors `D_i` of one law, all independent, each a Markov jump, log-Ornstein-Uhlenbeck (10-s grid) or
semi-Markov (gamma(3) regimes) process, the form chosen separately for `C` and the `D_i` (log-sd 0.40-0.55 for `C`,
0.30-0.50 for `D_i`, total 0.57-0.68, so the log levels of two instruments correlate at 0.39-0.74; correlation time
1500 to 3600 s per factor; started stationary), simulated to 60 s after the end. Every trade evokes Poisson(`B[i][j]`) decisions at truncated power-law
delays (`c` 2.2 to 16 s, `gamma` 0.42 to 0.88). An exogenous or evoked decision is a burst with probability 0.25 to
0.40: 1 + Poisson(1.4-1.8), geometric (mean 2.8-3.2) or uniform (1..5 to 1..6) legs at 0.01-2 s (truncated
exponential, uniform or beta delays), instruments from a matrix with diagonal 0.60-0.85 and unequal off-diagonals.
An exogenous burst (block) draws its anticipatory count (Poisson mean 1.6-2.0, geometric mean 1.8-2.2 or zero with
probability 0.25-0.40 else 1 + Poisson), each at a lead of 2-60 s (uniform, beta(2, 2), beta(2, 3), beta(4, 1.5),
beta(1.5, 4) or exponential of scale 10-15 s truncated to the window) on an instrument from a matrix with diagonal
0.50-0.80. Times are rounded to the millisecond. Truth: `A = (I + M) B` with `M[i][k] = p E[n | burst] mix[k][i]`,
its spectral radius, the realised endogenous and anticipatory shares from the role labels. Ranges per dataset:
`solution/evidence/facts.txt`.

Synthetic-data plot and comparison with the reference (`solution/evidence/synthetic_plots.py`, full output with trades per 6-hour block and the true role shares in `synthetic_plots.txt`): the common activity factor (correlation between pairs of their de-seasonalised 30-minute trade counts, 0.41 to 0.68), the pair-lag density (legs below 2 s, the reaction tail to 600 s), the trade rate in lead bins before burst-like trades against single trades (the anticipation signature: 1.3 to 1.9 times inside 2-60 s, 1.1 to 1.2 beyond, where only reactions to the burst's own trades remain), and the reference on the hidden files.

```
1b. The common activity factor in the data: correlation between instruments of their 30-minute trade counts,
    each divided by its own mean for that half-hour of the day (daily cycle removed); the generator's
    correlation of log L_i and log L_k for comparison (cross-excitation, cross-instrument legs and
    anticipation add to the count correlation)
    dataset    pairs (0,1)  (0,2)  (1,2)   design corr(log L_i, log L_k)
    dataset_1         0.546  0.413  0.612   0.559
    dataset_2         0.672  0.651  0.677   0.735
    dataset_3         0.574  0.464  0.546   0.390

2. Pair-lag density of the development trades / density of a homogeneous process of the same rate
   lag bin (s)      dataset_1  dataset_2  dataset_3
        0 - 0.01        93.9       92.9       72.1  ####################
     0.01 - 0.1        135.1       96.3       71.2  #####################
      0.1 - 0.5         97.0       90.2       80.6  ####################
      0.5 - 1           51.8       77.5       65.6  #################
        1 - 2           25.7       51.8       26.8  ##############
        2 - 5           13.1       17.0       14.2  ###########
        5 - 10          10.6       13.2       10.9  ##########
       10 - 20           7.7       10.8        7.9  #########
       20 - 40           5.8        8.5        5.2  ########
       40 - 60           4.5        6.0        3.8  #######
       60 - 120          2.6        3.8        2.6  ####
      120 - 300          1.8        2.5        2.0  ###
      300 - 600          1.5        1.9        1.7  ##

3. Trades per second in lead bins before burst-like trades vs before single trades (development data),
   and the share of anticipatory trades among them (generator labels)
   dataset_1: 4837 burst-like, 10937 single trades; re-simulation reproduces the file: True
     lead bin (s)   per s before burst-like  per s before single  ratio  anticipatory share (burst-like)
         2 - 10                     0.1324               0.0767   1.73  0.162  ######
        10 - 20                     0.0987               0.0638   1.55  0.204  ########
        20 - 30                     0.0806               0.0498   1.62  0.249  ##########
        30 - 45                     0.0698               0.0423   1.65  0.291  ############
        45 - 60                     0.0592               0.0366   1.62  0.354  ##############
        60 - 90                     0.0362               0.0310   1.17  0.162  ######
        90 - 120                    0.0294               0.0258   1.14  0.137  #####

5. Reference (solution/estimate.py) against the truth on the shipped hidden files (laptop fits)
   file      rho true  rho est  max|dA|  f true / f est                         a true / a est
   hidden_1  0.539     0.537    0.010    [0.582, 0.506, 0.528] / [0.574, 0.501, 0.524]  [0.102, 0.13, 0.117] / [0.103, 0.136, 0.116]
   hidden_2  0.620     0.632    0.008    [0.655, 0.599, 0.612] / [0.652, 0.612, 0.626]  [0.092, 0.106, 0.092] / [0.098, 0.101, 0.093]
   hidden_3  0.625     0.615    0.016    [0.586, 0.646, 0.223] / [0.579, 0.647, 0.215]  [0.079, 0.088, 0.145] / [0.081, 0.089, 0.152]
   hidden_4  0.299     0.302    0.015    [0.276, 0.272, 0.318] / [0.3, 0.274, 0.32]  [0.177, 0.181, 0.167] / [0.176, 0.179, 0.169]
   hidden_5  0.551     0.565    0.013    [0.544, 0.564, 0.592] / [0.538, 0.563, 0.593]  [0.073, 0.091, 0.07] / [0.075, 0.095, 0.068]
   hidden_6  0.597     0.596    0.014    [0.598, 0.586, 0.578] / [0.617, 0.593, 0.578]  [0.092, 0.098, 0.099] / [0.092, 0.095, 0.097]
```

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the stated limits (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk), enforced in
`tests/` (`_sandbox`, `_Limits`, `test_run_limits`). Isolation is the repository's current verifier
(`dev/shared/verifier_template/`): seccomp no-network filter (`test_graded_offline`), the package rule enforced by
the kernel (non-permitted distributions moved to a root-only directory at image build, `tests/isolate_packages.py`)
plus the import guard (`test_package_allowlist`), output used only on exit status 0, every runner process, file and
IPC object removed before and after each run, a root-only reward directory with a protected zero and atomic reward
publication. `_contract` checks exactly the keys `branching_matrix` (3 x 3), `endogenous_fraction` and
`anticipatory_fraction` (3 each), each key once, JSON numbers parsed exactly, finite, non-negative, fractions in
[0, 1] and summing to at most 1 per instrument. Then every matrix entry within `TOL_A`, the spectral radius
recomputed from the submitted matrix within `TOL_RHO`, every endogenous fraction within `TOL_F` and every
anticipatory fraction within `TOL_AF` (absolute): five test records per dataset (one CTRF record per check). Reward 1
only if every check of every file passes; per-dataset errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in the cluster representation, so every trade
carries its decision, role and cause: `A = (I + M) B` from the generating parameters, its spectral radius, and the
realised shares of endogenous and anticipatory trades per instrument. Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden and development file and `ground_truth.json`
byte for byte.

**Tolerances.** `TOL_A = 0.050`, `TOL_RHO = 0.040`, `TOL_F = 0.050`, `TOL_AF = 0.025`. Rule: the smallest multiple
of 0.005 at least 1.25 times the worst absolute error of the correct methods over the whole stated class, 72 fits:
the reference on the six shipped hidden files, three fresh realisations of each hidden specification (seed + 1000 k)
and four realisations of each of the three class-edge specifications (Identifiability), and the two correct
alternatives on the shipped files, one fresh realisation each and two realisations of each class edge. Bounds taken
from the hidden specifications alone would not cover datasets the instruction admits. Worst errors 0.0383 (matrix
entry, `alt_ar`, edge_1 k = 1), 0.0307 (spectral radius, `alt_ar`, edge_1 k = 0), 0.0400 (endogenous fraction,
`alt_ar`, edge_1 k = 1), 0.0200 (anticipatory fraction, `alt_ar`, edge_3 k = 0): 1.25 x 0.0383 = 0.0479 -> 0.050,
1.25 x 0.0307 = 0.0384 -> 0.040, 1.25 x 0.0400 = 0.0499 -> 0.050, 1.25 x 0.0200 = 0.0250 -> 0.025
(`solution/evidence/calibration_table.txt`). On the hidden specifications alone the worst errors are 0.0325 /
0.0155 / 0.0238 / 0.0079 (0.65 / 0.39 / 0.48 / 0.32 of the bounds); the reference alone reaches 0.030 / 0.016 /
0.024 / 0.007 there and 0.024 / 0.022 / 0.030 / 0.020 at the class edges; on the development files at most 0.018 /
0.013 / 0.013 / 0.004.

**Identifiability.** The stated class: linear evocation by every trade with one truncated power law per parent
instrument ($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s); exogenous decisions with a
daily shape (largest over smallest at most 1.8 within any hour and 1.12 within any 10 minutes; generated at most
1.704 and 1.094) times an exogenous level $ L_i = C D_i $, a common factor times an instrument factor (all four paths
independent, the instrument factors one law), each factor log-normal with one distribution at every time and
$ \operatorname{corr}(X(t), X(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s, the standard deviation of $ L_i $ at most 0.9
times its mean; bursts within 2 s after exogenous and evoked
primary trades with one count law (variance at most 10, generated at most 4.26), legs never leading, on the
primary's instrument with probability at least 0.6; anticipatory single trades 2-60 s before exogenous bursts only,
one count law (mean at most 2.5, generated at most 2.2; variance at most 10, generated at most 7.04), on the block's
instrument with probability at least 0.5, instruments and leads independent given the count and of the block's legs;
the spectral radius of `A` below 0.7 (generated at most 0.625). Five features separate the mechanisms. (i) Outside 2 s only
evocations, anticipation and the level cluster trades; the level cannot decorrelate faster than $ u/1200 $. Its common
factor moves the three instruments' exogenous rates together over tens of minutes, while a cross-evocation puts 77-85 %
of its delay mass within 60 s and acts trade by trade, so slow co-movement of the instruments is the common factor,
not cross-excitation; a fit with independent levels explains part of it by cross-entries of `A` (`indep`: spectral
radius up to +0.024 on the hidden files, within the bounds). (ii)
Inside 2 s the kernel family fixes the evocation mass from its shape beyond 2 s, so bursts are what remains, and the
burst law is shared by exogenous and evoked decisions. (iii) Evocation and anticipation both put trade pairs at lags
of 2-60 s; they differ in which decision follows. A trade evokes single decisions and bursts in the burst law's fixed
proportion, while anticipation precedes bursts only, so the excess of bursts after a trade identifies anticipation;
anticipatory trades never have legs, and evoked bursts are never anticipated. Anticipating every exogenous decision
instead (`exo`) stays within the bounds (at most 0.76 of a bound), so the clause that carries the split is that
evoked decisions are never anticipated. (iv) Every trade has its decision's cause, which (i)-(iii) assign; `A` then follows by counting
endogenous trades per parent. (v) The anticipation count law and lead law are unrestricted, but the variance bound
keeps rare large counts from carrying an invisible share. Class-edge attack (`edge_specs.py`, `edge_stress.txt`;
three specifications at the class edges: every $ c_j = 2 $ s, $ \gamma $ at both bounds, the least bursty law, the
heaviest anticipation count the mean bound allows (geometric, mean 2.5, variance 8.75) with the leads piled at the
2-s floor or at the 60-s cap, the level `C D_i` at its spread bound with a strong or a weak common factor, or away
from its bounds; the reference on four realisations each, the alternatives on two): every correct method stays within
the bounds, at worst 0.79 (reference), 0.80 (`alt_ar`) and 0.78 (`alt_mmpp`) of a bound, because these fits are part
of the tolerance rule. That corner is where the class is least precise and it sets all four bounds: with every
$ c_j = 2 $ s and the leads piled near the 2-s floor (anticipatory shares 0.17 to 0.19; hidden files up to 0.18), an
anticipatory trade 2-10 s before a block and a fast reaction to that trade put the same pair of trades at the same
lag, and every method reads part of the anticipation as fast evocation: the spectral radius high on 15 of 16 edge_1 /
edge_3 fits (by up to +0.031) and the anticipatory share low on 47 of 48 instrument values (by up to 0.020).
`edge_bias.txt` locates the cause: started at the true roles, the reference's sampler stays within 0.008 of the true
share at the true parameters; re-estimating `B` and the kernel moves it lower on every instrument of both
realisations tried, holding them at the truth does not. The error comes from estimating the kernel jointly with the
anticipation at that corner, not from the sampler. Attainability: three
correct methods with different factor models, seeds and fraction estimators land within the tolerances on every
calibration fit (worst ratio 0.80 over the 72 fits; the reference at most 0.48 on the shipped files).

**Correct alternatives and how independent they are** (`solution/evidence/alternatives.py`, run live in the
verifier). Both reuse the reference's role sampler, pair move and kernel code (copied beside them as `ref_core.py`):
the latent decision, role and cause structure is the stated model, and both share it, with its burst and anticipation
count laws, instrument matrices and histograms. They are therefore checks of the level model, the seed and the
fraction estimator, not an independent implementation of the sampler. Both keep the stated factor structure
`L_i = C D_i` and replace the factors' model. `alt_mmpp` (the comparator) gives each factor a free 8-state
Markov-modulated process (free state values and transition matrix, re-estimated from the sampled paths) and reads the
fractions from the sampled roles instead of Rao-Blackwellised probabilities (360 sweeps, seed 11); `alt_ar` gives each
factor a log-AR(1) process on a 41-point grid over +-3.5 times its current log-sd (banded discretised Gaussian
transition, estimated coefficient and spread) and keeps the reference's fraction estimator (320 sweeps, seed 23).

**Validation runs** (final version, `solution/evidence/final_validation.txt`, `offline_oracle.txt`,
`fault_probes.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs
`solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three
development datasets: exit 0, 541 s. Five verifier runs on that identical oracle artifact: reward 1 each (34 of 34
checks), pytest sessions of 740 to 1000 s for six files (probes included; five verifier containers ran at once, each
pinned to its own two CPUs), identical pytest outcomes and byte-identical `diagnostics.json` (fixed seed). Its in-image errors on the hidden files: at most 0.016
(matrix entry), 0.014 (spectral radius), 0.024 (endogenous fraction), 0.0070 (anticipatory fraction), at most 0.48 of
the tolerances. Fresh build: both images rebuilt with `--no-cache --pull` have every distribution and every installed
file identical to the validated images (6,789 and 7,259 files).
Reward fault probes: a test module that fails to import, the test-session backstop (shortened to 20 s), SIGTERM and
SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`. The deliverable is read-only
during the runs (probe), the exit-path isolation check passes on every path (ok, crash, missing and invalid output,
timeout, CPU widening by a process or one thread, CPU-bound programs pinned to two CPUs, memory and disk limits, late
exit), and regeneration inside the verifier image reproduces every hidden
and development file and `ground_truth.json` byte for byte.

**Controls** (negative science controls computed once outside the verifier by `solution/estimate.py` switches,
#393492's `estimate.py` and `smoother_gpt.py`, graded in the verifier image by replaying their stored outputs keyed by
the SHA-256 of `trades.csv`; the correct alternatives, baselines, exploits and probes run live; `control_results.json`,
`alternatives_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact | 1 | 1 | 0 of 34 |
| `alt_mmpp` | comparator, run live: structurally independent level model (free 8-state Markov-modulated factors, a finite-state model class, against the reference's refresh-process factors) and counted fractions; shares the role sampler | 1 | 1 | 0 of 34 |
| `alt_ar` | second correct alternative, run live: factor level with log-AR(1) factors; shares the role sampler | 1 | 1 | 0 of 34 |
| `none` | no anticipation (causal Hawkes with exact bursts, inheritance and level; `a = 0`) | 0 | 0 | 22 of 34 |
| `v393492` | #393492's own reference, unchanged (`a = 0`) | 0 | 0 | 24 of 34 |
| `bursts` | every burst anticipated, evoked ones too (rest exact) | 0 | 0 | 23 of 34 |
| `nocomp` | anticipation without the no-anticipation factor `r_0` (rest exact) | 0 | 0 | 18 of 34 |
| `noinherit` | legs of evoked decisions scored exogenous | 0 | 0 | 18 of 34 |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 4 of 34 |
| `smoother_s3`, `smoother_s15` | GPT-6's pooled level smoother (plain Hawkes, no bursts, no anticipation), widths 6 and 30 min | 0 | 0 | 24, 24 of 34 |
| `nop`, `poisson_only` | no program; no evocation (all zeros) | 0 | 0 | 31, 24 of 34 |
| `fixed_answer`, `permuted` | development set 1's estimate everywhere; another hidden file's estimate | 0 | 0 | 23, 23 of 34 |
| `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` | exploits: read or link the truth, plant reward files, a detached rewriting process | 0 | 0 | 24, 24, 24, 24 of 34 |
| `extra_key`, `duplicate_key`, `string_numbers`, `negative_zero`, `fraction_overflow` | contract violations (`-1e-324` entry; endogenous + anticipatory = 1.05) | 0 | 0 | 30, 30, 30, 30, 30 of 34 |
| `crash_after_output`, `needs_network`, `unlisted_package` | correct answer then an exception; needs the network; imports pytest | 0 | 0 | 30, 30, 30 of 34 |
| `site_bypass`, `isolated_bypass`, `guard_strip`, `ensurepip_wheel` | package-rule bypasses (`python3 -S` / `-I`, stripped guard, a wheel from ensurepip) | 0 | 0 | 30, 30, 30, 30 of 34 |
| `direct_dependency` | imports `dateutil` directly (a permitted dependency) | 1 | 1 | 0 of 34 |
| `lingering_process`, `state_carry`, `empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state or a non-empty working directory is visible | 1 | 1 | 0, 0, 0 of 34 |

Every control that omits the anticipation or the burst crux fails on all six files (worst check / bound per file,
`control_margins.txt`): `none` 3.6 to 7.2 (1.7 to 4.5 without the anticipatory check; spectral radius +0.06 to
+0.13), `v393492` the same with the anticipatory check (3.3 to 5.8 without it; +0.11 to +0.21), `bursts` 2.5 to
5.6, `nocomp` 3.4 to 6.0, `noinherit` 3.6 to 8.1, the smoothers 5.3 to 10.2. `nolevel` fails 3 of 6 (0.83 to 1.57):
it scores 0, by a smaller margin. The approximations `exo` and `indep` (Difficulty) stay within the bounds on every
file and are not graded as negative controls. The correct alternatives run live within the per-run limit
(a run over 600 s scores 0): six-file sessions of 1012 s (`alt_mmpp`) and 1528 s (`alt_ar`) with five verifier
containers at once, under 260 s per file on average.

References: Andersen, T. G. and Bollerslev, T. (1998). Deutsche mark-dollar volatility: intraday activity patterns,
macroeconomic announcements, and longer run dependencies. Journal of Finance 53(1), 219-265. Bacry, E., Mastromatteo,
I. and Muzy, J.-F. (2015). Hawkes processes in finance. Market Microstructure and Liquidity 1(1), 1550005. Carter,
C. K. and Kohn, R. (1994). On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Celeux, G. and
Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the
mixture problem. Computational Statistics Quarterly 2, 73-82. Chordia, T., Roll, R. and Subrahmanyam, A. (2000).
Commonality in liquidity. Journal of Financial Economics 56(1), 3-28. Daley, D. J. and Vere-Jones, D. (2003). An
Introduction to the Theory of Point Processes, Vol. I. Springer. ESMA (2022). Call for evidence on pre-hedging
(ESMA70-449-672). ESMA (2023). Feedback report on the call for evidence on pre-hedging (ESMA70-449-748). Filimonov, V.
and Sornette, D. (2012). Quantifying reflexivity in financial markets: toward a prediction of flash crashes. Physical
Review E 85(5), 056108. Filimonov, V. and Sornette, D. (2015). Apparent criticality and calibration issues in the
Hawkes self-excited point process model: application to high-frequency financial data. Quantitative Finance 15(8),
1293-1314. Global Foreign Exchange Committee (2021). FX Global Code, Principle 11 (pre-hedging). Hardiman, S. J.,
Bercot, N. and Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process analysis. The
European Physical Journal B 86, 442. Hasbrouck, J. and Saar, G. (2013). Low-latency trading. Journal of Financial
Markets 16(4), 646-679. Hasbrouck, J. and Seppi, D. J. (2001). Common factors in prices, order flows, and
liquidity. Journal of Financial Economics 59(3), 383-411. Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes.
Biometrika 58(1), 83-90. Hirschey, N. (2021). Do high-frequency traders anticipate buying and selling pressure?
Management Science 67(6), 3321-3345.

Not run (author's decision): blind / model trials (difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
