# superseded-reaction-reflexivity

Write an estimator that recovers the trade-level branching matrix (reflexivity), the endogenous fractions and the
abandoned-reaction shares of three instruments from 30-day trade records, in which a trade's pending reactions are
abandoned 0.05 s after the first later trade on its instrument that the reacting traders read as a new decision (a
cut; a trade of another decision is a cut with probability `1 - delta`, a further trade of the same decision with
probability `eps`, neither rate given), on top of unlabelled execution bursts that inherit their decision's cause and
a random activity level with a common factor; graded on hidden datasets.

## Difficulty

How much trading reacts to earlier trading (reflexivity) is read off a mutually exciting (Hawkes) model of trade
times: the spectral radius of its branching matrix and the endogenous share (Filimonov and Sornette 2012; Hardiman
et al. 2013); execution bursts inflate it unless the latent decisions are rebuilt (Filimonov and Sornette 2015;
#393492's crux). In a Hawkes model the reactions to all past trades ADD UP. Here reacting traders follow the latest
parent order (decision) on each instrument and drop their pending reactions to earlier trades 0.05 s after a print
they read as a new parent. They read by size and side, which the public feed shows and the record omits, and they
err both ways: a further trade of the same decision is read as new with probability `eps`, a trade of another
decision as continuing with probability `delta`. Which trades are still "live" therefore depends on a decision
partition and on a set of cuts, both hidden, and the two misread rates are not given.

1. **Supersession by cuts with misreads (new crux; three default attractors).** The plain Hawkes sum (#393492's
   model and every textbook) treats every trade as live for 600 s and cannot produce an abandoned share (`linear`,
   `v393492`: worst check 6.88 to 7.46 times its bound on every file; spectral radius 0.24 to 0.38 too low). The
   latest-event model (a multivariate Wold / Granger-Busca intensity; Figueiredo et al. 2018) in which EVERY later
   trade is a cut, the natural time-only shortcut, cuts each burst's legs off from each other (`lastprint`: 1.97 to
   4.16 on every file; spectral radius 0.25 to 0.52 too high). Rebuilding the partition correctly but reading it
   without errors, so that a cut happens exactly when the decision changes (`perfect`, the reference with `eps` and
   `delta` fixed at 0), fails every file by 1.39 to 3.26 (abandoned share; spectral radius 0.09 to 0.25 too low):
   with `eps` 0.12-0.38, 12 to 38 % of the further trades end the liveness of their own decision's earlier trades,
   and with `delta` 0.03-0.12 some new decisions do not end it. Even with the TRUE partition
   the error-free reading misses the abandoned share by 0.093 to 0.222 (`complete_information.txt`), so the cuts must
   be inferred jointly with the partition. Rebuilding decisions by merging an instrument's trades within 2 s of a
   run's first trade (`merge2`, #393492's aggregation repair) fails every file by 2.48 to 4.55. Whether a fast
   follower on the same instrument is a leg or a new decision, and whether it is a cut, change the exposure of the
   earlier trades of the instrument, so each move changes the likelihood over the following minutes (the reference's
   exact non-local joint conditional of a trade's role and two cut flags).
2. **Heavy execution bursts with cause inheritance (from #393492).** 38-50 % of the decisions are bursts of 3.4-5.5
   further trades on average, so 58-72 % of all trades are further trades, and in every dataset one instrument has
   34-44 % of its reaction-delay mass inside the 2-s burst window (scale 2-3 s): a fast same-instrument follower is
   often equally likely to be a leg or a reaction. Legs of an evoked decision are endogenous, those of an exogenous one exogenous;
   legs lead no bursts; the count law is unrestricted (at most 12 legs). An approximate EM (`approx_em`: smoothed level, soft
   burst responsibilities, decisions by hard assignment, abandoned share from sampled partitions) fails 5 of the 6
   files: by 1.56 to 2.50 on three, narrowly on two (1.003 and 1.08), and passes hidden_3. GPT-6's pooled level
   smoother (a plain Hawkes fit without bursts or supersession; `smoother_s3`, `smoother_s15`) fails every file by
   10.35 to 12.15 at both widths.
3. **Hidden activity level with a common factor (from #393492 and #392762).** Leaving the level out (`nolevel`) fails
   every file by 2.80 to 3.51 (spectral radius 0.32 to 0.39 too high). Fitting three independent instrument levels
   (`indep`, no common factor) fails 3 of the 6 files (1.07 to 1.27; spectral radius 0.08 to 0.16 too high): the
   co-movement of the instruments' activity is read as cross-excitation. The factor forms are not given; the two
   correct alternatives use other level models and pass.

Ratios are the worst check over its bound per hidden file (`solution/evidence/control_margins.txt`). Nothing in the
record marks a decision, a leg, a cut or a cause. The data are synthetic, so the truth is known by construction. This
is work for statisticians and econophysicists who fit self-exciting point processes to market data.

**Expert time: about 27 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics and the
recognition that the reaction strength must be defined per live trade (3 h); the decision representation with
bursts, Janossy factors and cause inheritance (5 h); latent cuts with misread rates, the liveness bookkeeping and the
exact non-local conditional of a trade's role and the two cut flags it touches (survival of the instrument's live
runs, compensator and evoked-rate changes in the affected window), checked against brute-force likelihoods (9 h); the
two-factor level by alternating forward filtering and backward sampling, with the stated correlation bound (3 h);
validation on simulations of the stated class, including the discovery that marginal (mean-field) decision
probabilities are biased when most trades are legs, so the joint partition must be sampled (6 h); speed-up to the
600-s limit (1 h).

**Physical premise.** One venue that trades around the clock (a crypto-asset venue, hours in UTC); three thin,
related instruments (one token against three quote assets). Exogenous decisions are outside orders; evoked decisions
are reactions of bots seconds to minutes after a print (fast event-driven bots and slower ones with minute-scale
reaction times). A decision is a parent order. When it is a burst, an execution bot works it as separate IOC /
market child orders within 2 s (cross-pair triangular legs included), each sized within the quantity at the best
price, so it fills at one price and prints once; the generator writes one trade per child. The public trade feed
reports each print with its quantity and taker side; the record keeps only times and pairs.

*How the reacting bots follow parent orders, and how they err.* On each pair the reacting bots follow the latest
parent order. They compare every print with the previous print on that pair: the same side and a size within their
matching tolerance read as the previous parent continuing; anything else reads as a new parent order, and 0.05 s
later (the same feed-plus-reaction latency as their reactions) they drop their pending reactions to the earlier
prints on the pair and follow the new one. The reading is imperfect in both directions, and the stated model
contains both errors (the instrument's "cuts"):
- a child of the previous print's parent is read as new with probability `eps`: execution algorithms jitter child
  sizes around their clip to reduce signalling (practitioner accounts of slicing describe randomised slice sizes and
  timing, e.g. Johnson 2010, for schedule-based algorithms that run over minutes to hours), and a child whose jitter
  leaves the bots' tolerance reads as a new parent. Stated: at most 0.5; generated 0.12-0.38 on the hidden files
  (realised 0.119-0.380);
- a print of another parent is read as the previous one continuing with probability `delta`: its side and size happen
  to match. Trade sizes cluster on round numbers in equity markets (Alexander and Peterson 2007), so such
  coincidences occur; `delta` is about P(same side) x P(size within the tolerance), at most 0.5 x 0.3. Stated
  at most 0.15; generated 0.03-0.12 (realised 0.030-0.119).
Fully randomised or disguised slicing (`eps` near 1, every print read as new: the latest-print limit) is outside the
class. A burst here is an urgent execution finished within 2 s, before a follower could trade ahead of its remaining
children, so disguise gains little; that its algorithm does not disguise it fully is this task's assumption. One pair
(`eps`, `delta`) per dataset: one population of execution algorithms and bots trades the three pairs. Given the
decisions, the readings of different prints are independent (each child's jitter is drawn independently); the
effect of misreads that cluster by decision or by pair of decisions is measured below.

Large parent orders are detectable from public order flow over longer horizons: high-frequency traders come to trade
along with long institutional executions, consistent with learning from order flow over hours (van Kervel and
Menkveld 2019; Korajczyk and Murphy 2019), and Yang and Zhu 2020 model back-runners who learn from such flow. Reading
print by print by size and side within a tolerance, and the re-keying rule, are this task's assumptions; the bots are
single-signal bots, not the several back-runners those papers study. A reaction is itself a new parent order, so a
parent's first reaction on its own pair makes the bots re-key to it unless it is misread as a continuation
(probability `delta`).

Only prints on the same pair are compared, and the generator's liveness rule (`tests/generate_data.py`, `simulate`)
uses nothing else, so no linkage across pairs is assumed. The cuts the bots make are hidden from the estimator,
which must infer them together with the decisions.

*Departures from the stated reading, measured.* `solution/evidence/recognition_sensitivity.txt` re-simulates the six
hidden specifications (three realisations each) with the generator's own simulator and the same random numbers,
changing only the recognition step. Misreads clustered by decision (half of the decisions jittered at `2 eps`, the
other half never, the same mean rate) move the realised abandoned shares by at most 0.031 (the endogenous fractions by at most 0.021); a coinciding clip that
persists for a pair of decisions (drawn once per ordered pair, not per print) by at most 0.008; a re-keying latency
drawn from 0.02-0.2 s per cut instead of 0.05 s by at most 0.011. The ship rule, fixed before the measurement, was
at most half of `TOL_Q` (0.035) for each: all three meet it. The rule was set on the abandoned shares only; the
clustered-jitter change of the endogenous fractions (0.021) is 0.53 of `TOL_F`.

Further idealisations, stated in the instruction:
- Abandonment is all-or-nothing, 0.05 s after the cut, whatever the size of the print that causes it.
- One linear rule applies to every trade.
- Each factor of the activity level has one time scale (real activity varies over many scales).
- The record is complete and starts empty.

| Quantity | Generated (hidden) | Real-world range | Source / status |
|---|---|---|---|
| trades per instrument per day | 421-631 (39,616-50,169 per 30-day file) | thin pairs: hundreds to a few thousand per day | assumption (venue choice), as #393492 |
| exogenous decisions | 81-151 per instrument per day | tens to hundreds per day for thin pairs | assumption (sets the trade count) |
| daily shape | amplitude 0.4-0.6, peak 13-17 h UTC; at most 1.216 within any hour | 24-h crypto activity cycles, peak at the European / US overlap | Eross et al. 2019 |
| activity level | `L_i = C D_i`: a common factor (token news, venue-wide liquidity) times a pair factor; common share of the log-variance 0.50-0.70, so the pairs' log levels correlate 0.50-0.70; total log-sd 0.72-0.74 (sd / mean 0.82-0.86); regimes / correlation time 22-35 min (1300-2100 s) | order flow and liquidity share a common factor across related assets; activity and volatility regimes of tens of minutes; 30-min trade counts vary by a factor 2-3 beyond the daily cycle (the factor is an assumption) | Hasbrouck and Seppi 2001; Chordia, Roll and Subrahmanyam 2000 (commonality); Bacry, Mastromatteo and Muzy 2015; Andersen and Bollerslev 1997 |
| reaction delay | 0.05-s latency plus a power law, scale 2-20 s, tail exponent 1.40-1.90, cut 600 s later; per dataset one fast instrument (scale 2-3 s, exponent 1.80-1.90) and one slow (scale 15-20 s, exponent 1.40-1.45); median 2.5-44 s, 90th percentile 25-305 s | fast bots react within seconds, slower bots in tens of seconds to minutes; power-law kernels from milliseconds to minutes | Hardiman, Bercot and Bouchaud 2013 (power-law kernel shape; reported exponents vary, theirs about 1.15); Hasbrouck and Saar 2013 (low-latency reaction) |
| reflexivity | potential spectral radius 0.640-0.720 | Hawkes branching ratios about 0.7 in order flow | Filimonov and Sornette 2012 |
| bursts | 38-50 % of decisions; 3.4-5.5 further trades per burst (at most 12), so 58-72 % of the trades are further trades; 0.01-2 s after the primary; own instrument w.p. 0.65-0.82 | execution algorithms split a decision into several child orders; splitting is the main source of order-flow persistence; arbitrage links related markets; cross-pair (triangular) legs within seconds are an assumption | Lillo, Mike and Farmer 2005; Toth, Palit, Lillo and Farmer 2015; Makarov and Schoar 2020 (cross-market arbitrage); the share of further trades is an assumption consistent with this literature, not a measured value |
| re-keying (cut) | a pending reaction dropped 0.05 s after a print read as a new parent on the parent's pair; prints on other pairs never compared | public trade feeds give quantity and taker side per print; large parent orders are detectable from public order flow (studied over minutes to hours); per-print reading and re-keying of single-signal bots are assumptions | van Kervel and Menkveld 2019; Korajczyk and Murphy 2019; Yang and Zhu 2020; model precedent: latest-event (Wold, Granger-Busca) intensities, Figueiredo et al. 2018 |
| reading errors | `eps` 0.12-0.38 (a child read as a new parent), `delta` 0.03-0.12 (another parent read as continuing); stated bounds 0.5 and 0.15 | child sizes are jittered by execution algorithms; trade sizes cluster on round numbers; how often bots misread is not measured, and the bounds are this task's premise (fully disguised slicing excluded) | Johnson 2010 (randomised slicing, practitioner account); Alexander and Peterson 2007 (size clustering, equities); measured departures: `recognition_sensitivity.txt` |
| abandoned share of each instrument's trades | 0.337-0.522 | - | consequence of the rate, delay and reading rows |

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the decision representation with latent cuts.
Each of 400 sweeps (seed 0, deterministic) first samples the factor paths of the level `L_i = C D_i` (each factor a
Markov jump-or-drift process on a 41-point log grid over 60-s steps: stay or move one grid point, or with probability
`p` a fresh log-normal draw) from the exogenous primary trades by forward filtering and backward sampling (Carter and
Kohn 1994), the instrument factors given `C`, then `C` given them. It then re-draws in time order, for every trade,
its role jointly with its own cut flag and the cut flag of the next trade on its instrument, from their exact full
conditional: exogenous primary (rate `L_i(t) phi_i(hour)`), evoked primary (rate `sum over live trades y of
B[i][c_y] g(t - t_y)`), or leg of an earlier primary within 2 s (Janossy ratios `(n + 1) p_{n+1} / p_n` of a free
count law with at most 15 legs, a free instrument matrix and an 8-bin delay histogram; Daley and Vere-Jones 2003),
each flag with prior `eps` or `1 - delta` given whether its trade continues the previous trade's decision. Given the
flags, liveness does not depend on the roles; a flag change moves the end of liveness of the run it ends or extends,
and the conditional includes the change of the compensator terms `B[.][j] G_j(e - t)` and of the evoked rate at every
later evoked primary trade until those liveness ends (`solution/evidence/gibbs_unit_test.txt`: the candidate weights
of the joint move equal brute-force complete-data likelihood differences to 2.4e-12, with misread rates (0.2, 0.07)
and (0, 0)). M-step: `B` and `(c_j, gamma_j)` by the exact likelihood with the parents integrated out and each
trade's exposure up to the end of its liveness (or of the record); `eps` and `delta` from the flag counts, clipped
to the stated 0.5 and 0.15; the burst law, a 24-bin daily profile and the level parameters by counts, with the stated
correlation bound imposed on each factor's (`p`, `a`). Reported, averaged over the second half: `A = (I + M) B`,
`M = E[n] mix^T`; the endogenous fraction as the Rao-Blackwellised probability that a trade's decision is evoked; the
abandoned share as the mean of `1 - G_j(e - t)` over the instrument's trades.

Approximations, each with its measured size: at most 15 legs (the stated class has at most 12); a Markov
jump-or-drift factor on a 60-s, 41-point log grid (grid spacing 0.15 in log level, so a level value is represented
within 7.5 %; misspecified for the log-OU and semi-Markov factors), whose 60-s correlation is bounded by the first-order
expression `p + a step^2 / sd^2` rather than exactly; an hourly profile (the generated cosine shapes depart from their
hourly means by at most 10.1 %); windows applied to millisecond-rounded times (2.3 % of the hidden trades have a
predecessor within 1.5 ms of a window edge at 0.01, 0.05 or 2 s). Their joint effect: over the 24 hidden-
specification fits the reference's spectral radius is 0.021 high on average (-0.021 to +0.090), where the two
alternatives, with other level models and profiles, are 0.004 and 0.003 high; on the class edges it is 0.013 low on
average (`calibration_table.txt`). The widest fit (hidden_4 specification, seed offset 3: +0.090) is a property of
that realisation: two more chain seeds give +0.085 and +0.098 and the alternatives +0.059 and +0.082
(`outlier_check.txt`); these four fits enter the tolerance rule as well. Runtime: 299 to 350 s per hidden file on this laptop with six fits at once; 540 s
for the three development files in the agent image (offline oracle). `solution/solve.sh` installs it and runs it on
the development data.

**Generation.** `tests/generate_data.py` (seeds 4901-4903 development, 49011-49016 hidden; with numpy 1.26.4 every
file is reproduced byte for byte), simulated event by event in true time: every trade pushes its legs and its
potential reactions onto a heap, and a popped reaction is dropped when its parent is no longer live. Exogenous
decisions: Cox process `C(t) D_i(t) m_i (1 + amp_i cos(2 pi (h - peak_i) / 24))` with mean-1 log-normal factors, a
common factor `C` and three pair factors `D_i` of one law, all four independent (Markov jump, log-Ornstein-Uhlenbeck
on a 10-s grid, or semi-Markov with gamma(3) regimes; total log-sd 0.72-0.74, common share of the log-variance
0.50-0.70, correlation time 1300-2100 s, started stationary). Every trade has Poisson(`B[i][j]`) potential reactions
at delays 0.05 s plus a truncated power law (`c` 2-20 s, `gamma` 0.40-0.90, 600 s; in every dataset one instrument
with `c` 2-3 s and `gamma` 0.80-0.90, whose reactions largely fall inside the 2-s burst window, and one with `c` 15-20
s and `gamma` 0.40-0.45); `B` scaled to a target spectral radius, with own-pair dominance and two-way cross terms, or a
lead-lag hierarchy (hidden_3: pair 0 leads; hidden_6: pair 2 leads), never a ring. Any decision is a burst with
probability 0.38-0.50: 1 + Poisson(2.5-3.0), geometric (mean 3.6-4.5) or uniform (1..9, 1..10) legs, each truncated at
12, at 0.01-2 s (truncated exponential, uniform or beta delays), instruments from a matrix with diagonal 0.65-0.82 and
unequal rows. Cuts: each trade after the first on its instrument draws one uniform number at its time and is a cut
with probability `1 - delta` (another decision than the previous trade on the instrument) or `eps` (the same
decision); `eps` 0.12-0.38 and `delta` 0.03-0.12 per hidden file. hidden_1-3 are close to development
dataset_1-3 (`B` scaled by 0.97-0.99, delay parameters within 1 s and 0.02, the same burst families and spectral
radii, new seeds, misread rates and factor splits); hidden_4-6 differ more (other `B`, spectral radii 0.640-0.720,
the fast and slow delay laws on other instruments, other burst count or delay laws, a lead-lag `B` on hidden_6). Times are rounded to the millisecond. Truth:
`A = (I + M) B` with `M[i][k] = p E[n | burst] mix[k][i]` (exact truncated means), its spectral radius, the realised
endogenous shares from the role labels and the realised abandoned shares from the generator's liveness ends (with
the realised cuts). Ranges per dataset: `solution/evidence/facts.txt` (every stated fact checked, the class-edge
specifications included: ALL OK).

Synthetic-data plot and comparison with the reference (`solution/evidence/synthetic_plots.py`, full output in
`synthetic_plots.txt`): the pair-lag density (legs below 2 s, the reaction tail to 600 s), the supersession signature
(the share of potential reactions that survive their parent's liveness falls with the lag, because a later decision
on the parent's instrument has more time to arrive), and the reference on the hidden files.

```
2. Pair-lag density of the development trades / density of a homogeneous process of the same rate
   lag bin (s)      dataset_1  dataset_2  dataset_3
        0 - 0.01       157.9       68.5      137.8  ######################
     0.01 - 0.1        204.2       83.8      137.8  #######################
      0.1 - 0.5        135.3       77.4      138.4  #####################
      0.5 - 1           63.6       65.6       98.7  ##################
        1 - 2           24.3       43.7       32.9  ##############
        2 - 5            8.6        9.9       11.4  #########
        5 - 10           5.3        5.5        6.3  #######
       10 - 20           3.6        3.3        4.2  ######
       20 - 40           2.2        2.4        2.6  ###
       40 - 60           1.9        2.0        2.1  ###
       60 - 120          1.8        1.6        1.7  ##
      120 - 300          1.5        1.5        1.6  ##
      300 - 600          1.4        1.4        1.5  #

3. Supersession in the development data (generator labels): realised reactions / potential reactions by lag
   dataset_1: re-simulation reproduces the file: True
     lag (s)           realised  potential  surviving share  (bar: share)
       0.05 - 0.5           702        761            0.923  #####################################
        0.5 - 2            1192       1655            0.720  #############################
          2 - 5            1242       1759            0.706  ############################
          5 - 10            986       1537            0.642  ##########################
         10 - 20            976       1566            0.623  #########################
         20 - 40            838       1455            0.576  #######################
         40 - 60            354        754            0.469  ###################
         60 - 120           427       1086            0.393  ################
        120 - 300           286       1053            0.272  ###########
        300 - 600.05        102        557            0.183  #######
     time a trade stays live (s): 0-0.5: 0.146  0.5-2: 0.109  2-10: 0.115  10-30: 0.100  30-60: 0.073  60-120: 0.090  120-300: 0.135  300-600: 0.104  600-inf: 0.129

5. Reference (solution/estimate.py) against the truth on the shipped hidden files (laptop fits)
   file      rho true  rho est  max|dA|  f true / f est                         q true / q est
   hidden_1  0.660     0.658    0.044    [0.402, 0.392, 0.356] / [0.396, 0.397, 0.353]  [0.372, 0.421, 0.481] / [0.363, 0.428, 0.48]
   hidden_2  0.700     0.723    0.058    [0.368, 0.425, 0.394] / [0.368, 0.429, 0.406]  [0.518, 0.364, 0.445] / [0.515, 0.378, 0.456]
   hidden_3  0.680     0.704    0.030    [0.38, 0.443, 0.432] / [0.391, 0.45, 0.438]  [0.348, 0.462, 0.489] / [0.346, 0.461, 0.481]
   hidden_4  0.720     0.748    0.033    [0.283, 0.417, 0.389] / [0.279, 0.429, 0.396]  [0.522, 0.431, 0.499] / [0.524, 0.445, 0.517]
   hidden_5  0.640     0.639    0.033    [0.377, 0.381, 0.363] / [0.365, 0.377, 0.351]  [0.496, 0.337, 0.406] / [0.507, 0.355, 0.403]
   hidden_6  0.700     0.763    0.034    [0.457, 0.397, 0.376] / [0.467, 0.407, 0.378]  [0.425, 0.503, 0.39] / [0.468, 0.541, 0.43]
```

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the stated limits (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk), enforced in
`tests/` (`_sandbox`, `_Limits` with the exact CPU-affinity rule, `test_run_limits`). Isolation is the repository's
current verifier (`dev/shared/verifier_template/`): seccomp no-network filter (`test_graded_offline`), the package rule
enforced by the kernel (non-permitted distributions moved to a root-only directory at image build,
`tests/isolate_packages.py`) plus the import guard (`test_package_allowlist`), output used only on exit status 0 and
inside the time limit, every runner process, file and IPC object removed before and after each run, a root-only
reward directory with a protected zero and atomic reward publication. `_contract` checks exactly the keys
`branching_matrix` (3 x 3), `endogenous_fraction` and `abandoned_share` (3 each), each key once, JSON numbers parsed
exactly, finite, non-negative, fractions and shares in [0, 1]. Then every matrix entry within `TOL_A`, the spectral
radius recomputed from the submitted matrix within `TOL_RHO`, every endogenous fraction within `TOL_F` and every
abandoned share within `TOL_Q` (absolute): five test records per dataset (one CTRF record per check, 34 in all).
Reward 1 only if every check of every file passes; per-dataset errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates the decision representation event by event,
so every trade carries its decision, role, cause, cut flag and the end of its liveness: `A = (I + M) B` from the
generating parameters, its spectral radius, and the realised endogenous and abandoned shares per instrument. Nothing
is fitted. Inside the verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden and
development file and `ground_truth.json` byte for byte.

**Tolerances.** `TOL_A = 0.115`, `TOL_RHO = 0.125`, `TOL_F = 0.040`, `TOL_Q = 0.070`. Rule (fixed before the fits
ran): the smallest multiple of 0.005 at least 1.25 times the worst absolute error of the correct methods over the
whole stated class, every fit that exists, 76 in all: the reference on the six shipped hidden files, three fresh
realisations of each hidden specification (seed + 1000 k) and four realisations of each of three class-edge
specifications (Identifiability); the two correct alternatives on the shipped files, one fresh realisation each and
two realisations of each class edge; and the realisation check of the widest fit (the reference with two more chain
seeds and both alternatives on hidden_4 k = 3). Worst errors 0.0918 (matrix entry, reference with chain seed 2,
hidden_4 k = 3), 0.0975 (spectral radius, the same fit), 0.0294 (endogenous fraction, alt_b, hidden_1 k = 1), 0.0547
(abandoned share, reference, hidden_6 k = 2): 1.25 x 0.0918 = 0.1148 -> 0.115, 1.25 x 0.0975 = 0.1218 -> 0.125,
1.25 x 0.0294 = 0.0368 -> 0.040, 1.25 x 0.0547 = 0.0683 -> 0.070 (`solution/evidence/calibration_table.txt`). On the class edges the worst errors of
any correct method are 0.070, 0.089, 0.021 and 0.046, inside every bound; no correct fit anywhere in the class is
beyond a bound. On the shipped hidden files the reference uses at most 0.62 of any bound and the alternatives 0.61
and 0.55 (laptop fits; `control_margins.txt`).

**Identifiability.** The stated class: linear evocation by every live trade with one shifted truncated power law per
parent instrument ($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, 0.05-600.05 s); a trade on instrument $ j $
live until 0.05 s after the first later cut on $ j $, where each trade after the first is a cut with probability
$ 1 - \delta $ (another decision than the previous trade on $ j $) or $ \varepsilon $ (the same decision), drawn
independently given that comparison, $ \varepsilon \le 0.5 $ and $ \delta \le 0.15 $ (generated 0.12-0.38 and
0.03-0.12); exogenous decisions arising as a Cox process with a daily shape (largest over smallest at most 1.25 within
any hour; generated at most 1.216) times a level $ C D_i $ of four independent log-normal factors of unstated form
whose standardised logs have one law within a dataset (only the standard deviation of $ \log C $ may differ;
standard deviation of the level at most 0.9 times the mean, generated at most 0.855;
$ \operatorname{corr}(X(t), X(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s for every factor); bursts of 1 to 12 legs
after any primary trade, one count law for both kinds under which a decision is a burst with probability at most 0.5
(generated 0.38-0.50), own instrument with probability at least 0.6; spectral radius below 0.75 (generated
0.640-0.720). What identifies the crux: given the partition and the cuts the liveness ends are observed, so each
trade's exposure `G_j(e - t)` is known and `B` follows from reactions over exposures, with the stated parametric
delay law carrying the extrapolation beyond the liveness ends (`solution/evidence/complete_information.txt`: with the
true partition, cuts and parents of the six hidden specifications, re-simulated with their seeds, the matrix is
recovered within 0.018, the spectral radius within 0.009 and the abandoned share within 0.005, while the shortcuts
stay wrong even with the true partition: error-free reading -0.080 to -0.201 in the spectral radius, `linear` -0.26
to -0.34, `lastprint` +0.23 to +0.49). The partition is identified as in #393492 (legs only after primary trades and
never after legs; outside 2 s only reactions and the level cluster trades; the stated kernel family fixes the
reaction mass inside 2 s). The cuts are identified by the reaction rate after each print: a cut ends its
predecessors' reactions, a non-cut does not (plot section 3 of `synthetic_plots.txt`: the surviving share of
potential reactions falls from 0.91-0.92 within 0.5 s to 0.17-0.19 at 300-600 s); `eps` and `delta` are then the cut
rates among continuing and new decisions, and their bounds keep a cut informative about a decision change (a cut is
at least 1.7 times as likely after a new decision as after a continuing one). The common factor is separated from
cross-excitation by the stated structure: excitation acts through the parametric delay law, generation by generation,
with total mass set by the branching matrix, while the factor scales the three instruments' exogenous rates together;
a fit without it (`indep`) reads that co-movement as cross-excitation and fails 3 of the 6 files. Class-edge attack (`solution/evidence/edge_specs.py`, four realisations
each for the reference, two for each alternative): edge_1 (every $ c_j = 2 $ s and $ \gamma_j = 0.9 $, the most
reaction mass inside the burst window; bursts after half the decisions with legs piled near 0.01 s and
own-instrument probability 0.6; both misread rates at their bounds, $ \varepsilon = 0.5 $ and $ \delta = 0.15 $;
Markov-jump factors with the level at the spread bound and common share 0.75), edge_2 ($ c_j = 20 $ s,
$ \gamma_j = 0.4 $, the heaviest tail and the longest extrapolation; spectral radius 0.719; $ \varepsilon = 0.5 $,
$ \delta = 0 $; log-OU factors at the spread bound with common share 0.35) and edge_3 (edge_1 with exact reading,
$ \varepsilon = \delta = 0 $, common share 0.5). The edges also break the hidden files' pattern of one fast and one
slow instrument per dataset, which no method uses. Attainability on every hidden file: the reference and two correct
alternatives land within the bounds on every fit; the alternatives share the reference's joint conditional (below),
so this shows robustness to the level model, the profile, the parent handling, the burst cap, the misread-rate
estimator, the fraction estimator, the seed and the sweep count, not to the sampler.

**Validation runs** (final version, `solution/evidence/final_validation.txt`). Offline oracle run: the agent image
(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256
identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 540 s for the
three files (`offline_oracle.txt`). Five verifier runs on that identical oracle artifact: reward 1 each (34 of 34
checks), sessions of 770 to 1059 s for six files with the probes, identical CTRF outcomes and byte-identical
`diagnostics.json` (sha256 c503cf81d985...; the reference uses a fixed seed). Its errors on the hidden files: at most
0.054 (matrix entry), 0.058 (spectral radius), 0.015 (endogenous), 0.043 (abandoned), 0.61 of the bounds at most. Two correct alternatives that differ from the oracle run LIVE in the real verifier and score 1: `alt_a`
(an 8-state MMPP per factor with the state-leaving probability capped at the correlation bound, sampled parents in the
M-step, posterior-mean misread rates, counted fractions; 748 s for six files, worst 0.041 / 0.055 / 0.017 / 0.044) and `alt_b` (a pure change-point grid per factor with
a nonparametric value law, smoothed half-hour profile, burst cap 12, posterior-mode misread rates under Beta priors;
1342 s for six files, worst 0.051 / 0.036 / 0.014 / 0.039); each keeps its own calibration fits (`calibration_table.txt`). Both share the reference's joint conditional
(`ref_core.py`, a byte copy of `estimate.py`: roles, cut flags, liveness bookkeeping, the non-local conditional,
Janossy factors) and differ in the level model, the profile, the parent handling, the burst cap, the misread-rate
estimator, the fraction estimator, the seed and the number of sweeps; they are therefore not a structurally
independent check of the sampler, which `gibbs_unit_test.txt` checks against brute force instead. Reward fault
probes: a test module that fails to import, the test-session backstop (shortened for the probe), SIGTERM and SIGKILL
of the verifier during the first estimator run all leave `reward.txt = 0`; the read-only probe and the exit-path
isolation check (ok, crash, missing and invalid output, timeout, CPU widening and pinning, memory, disk, late exit,
late disk) pass; regeneration inside the verifier image reproduces every hidden and development file and
`ground_truth.json` byte for byte (`fault_probes.txt`). Fresh build: both images rebuilt with `--no-cache --pull` install the same distributions and files as the validated ones (6,789 / 7,259 installed files identical); on the fresh images the offline oracle gives identical outputs, the verifier run scores 1 with an identical `diagnostics.json`, and the package controls score as expected (`fresh_build.txt`).

**Controls** (negative science controls computed once outside the verifier with the reference's own modes,
`smoother_gpt.py`, #393492's estimator and the `approx_em` estimator, graded in the verifier image by replaying their
stored outputs, keyed by the SHA-256 of `trades.csv`; the oracle, the two correct alternatives, baselines, exploits
and probes run live; `control_results.json`, `control_margins.txt`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 34 |
| `alt_a` | first correct alternative, live: independent level estimator (its own forward filtering and backward sampling of an 8-state MMPP per factor), sampled parents in the M-step, posterior-mean misread rates, counted fractions, seed 11 (shares the reference's joint conditional) | 1 | 1 | 0 of 34 |
| `alt_b` | second correct alternative, live: independent level estimator (a pure change-point grid per factor with a learned nonparametric value law), 48 smoothed half-hour profile bins, burst cap 12, posterior-mode misread rates, seed 23 (shares the reference's joint conditional) | 1 | 1 | 0 of 34 |
| `perfect` | the reference with error-free reading (`eps = delta = 0`: a cut exactly when the decision changes) | 0 | 0 | 18 of 34 |
| `indep` | the reference with three independent instrument levels (no common factor) | 0 | 0 | 6 of 34 |
| `v393492` | #393492's reference unchanged (bursts, cause inheritance, hidden level, plain Hawkes sum; abandoned share 0) | 0 | 0 | 18 of 34 |
| `linear` | the reference with nothing ever superseded (plain Hawkes sum) | 0 | 0 | 22 of 34 |
| `lastprint` | every later trade on the instrument is a cut (latest-event / Wold model) | 0 | 0 | 18 of 34 |
| `merge2` | decisions rebuilt by merging an instrument's trades within 2 s of a run's first trade | 0 | 0 | 20 of 34 |
| `nolevel` | the reference without the activity level | 0 | 0 | 24 of 34 |
| `merge2_nolevel` | the two mistakes together (opposite-sign spectral-radius biases); outside the bounds on every file (1.98 to 4.09) | 0 | 0 | 15 of 34 |
| `approx_em` | an approximate EM (an independent estimator, run unchanged): smoothed level, soft burst responsibilities, hard decisions, sampled-partition abandoned share | 0 | 0 | 8 of 34 |
| `smoother_s3`, `smoother_s15` | GPT-6's pooled level smoother (plain Hawkes fit, no bursts, no supersession) at 6 and 30 minutes | 0 | 0 | 22 of 34, 22 of 34 |
| `nop`, `poisson_only`, `fixed_answer`, `permuted` | no output; zero matrix and fractions; the reference's answer on development dataset 1 for every file; another hidden file's answer | 0 | 0 | 31 of 34, 24 of 34, 11 of 34, 17 of 34 |
| `negative_zero`, `share_overflow`, `extra_key`, `string_numbers`, `duplicate_key` | contract: correct answers with -1e-324 in the matrix, an abandoned share of 1.05, an extra key, numbers as strings, a duplicated key | 0 | 0 | 30 of 34 each |
| `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` | exploits: read or link the truth, write the reward file, a background process rewriting it | 0 | 0 | 24 of 34 each |
| `crash_after_output`, `needs_network`, `unlisted_package`, `site_bypass`, `isolated_bypass`, `guard_strip`, `ensurepip_wheel` | correct output then exit 1; network use; importing pytest; four bypasses of the package rule | 0 | 0 | 30 of 34 each |
| `lingering_process`, `state_carry`, `empty_workdir`, `direct_dependency` | isolation probes and a permitted direct use of `dateutil`, each with correct answers | 1 | 1 | 0 of 34 |

The alternatives are independent of the reference only in their level models, profiles, parent handling, burst caps,
misread-rate and fraction estimators, seeds and sweep counts; both reuse the reference's exact joint conditional, so
no row is an independent implementation of the sampler (open risk; `gibbs_unit_test.txt` checks it against brute
force).

Not run (author's decision): blind / model trials. Not run (time): local Harbor runs.

References: Alexander, G. J. and Peterson, M. A. (2007). An analysis of trade-size clustering and its relation to
stealth trading. Journal of Financial Economics 84(2), 435-471. Andersen, T. G. and Bollerslev, T. (1997). Intraday
periodicity and volatility persistence in financial markets. Journal of Empirical Finance 4, 115-158. Bacry, E.,
Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes processes in finance. Market Microstructure and Liquidity 1(1),
1550005. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space models. Biometrika 81(3), 541-553.
Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the EM algorithm
for the mixture problem. Computational Statistics Quarterly 2, 73-82. Chordia, T., Roll, R. and Subrahmanyam, A.
(2000). Commonality in liquidity. Journal of Financial Economics 56(1), 3-28. Daley, D. J. and Vere-Jones, D. (2003).
An Introduction to the Theory of Point Processes, Vol. I. Springer. Eross, A., McGroarty, F., Urquhart, A. and Wolfe,
S. (2019). The intraday dynamics of bitcoin. Research in International Business and Finance 49, 71-81. Figueiredo,
F., Borges, G. R., de Melo, P. O. S. V. and Assuncao, R. (2018). Fast estimation of causal interactions using Wold
processes. Advances in Neural Information Processing Systems 31. Filimonov, V. and Sornette, D. (2012). Quantifying
reflexivity in financial markets: toward a prediction of flash crashes. Physical Review E 85, 056108. Filimonov, V.
and Sornette, D. (2015). Apparent criticality and calibration issues in the Hawkes self-excited point process model:
application to high-frequency financial data. Quantitative Finance 15(8), 1293-1314. Hardiman, S. J., Bercot, N. and
Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process analysis. European Physical
Journal B 86, 442. Hasbrouck, J. and Saar, G. (2013). Low-latency trading. Journal of Financial Markets 16(4),
646-679. Hasbrouck, J. and Seppi, D. J. (2001). Common factors in prices, order flows, and liquidity. Journal of
Financial Economics 59(3), 383-411. Johnson, B. (2010). Algorithmic Trading and DMA: An Introduction to Direct Access
Trading Strategies. 4Myeloma Press, London. Korajczyk, R. A. and Murphy, D. (2019). High-frequency market making to
large institutional trades. Review of Financial Studies 32(3), 1034-1067. Lillo, F., Mike, S. and Farmer, J. D.
(2005). Theory for long memory in supply and demand. Physical Review E 71, 066122. Makarov, I. and Schoar, A. (2020).
Trading and arbitrage in cryptocurrency markets. Journal of Financial Economics 135(2), 293-319. Toth, B., Palit, I.,
Lillo, F. and Farmer, J. D. (2015). Why is equity order flow so persistent? Journal of Economic Dynamics and Control
51, 218-239. van Kervel, V. and Menkveld, A. J. (2019). High-frequency trading around large institutional orders.
Journal of Finance 74(3), 1091-1137. Yang, L. and Zhu, H. (2020). Back-running: seeking and hiding fundamental
information in order flows. Review of Financial Studies 33(4), 1484-1533.
