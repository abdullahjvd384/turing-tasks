# superseded-reaction-reflexivity

Write an estimator that recovers the trade-level branching matrix (reflexivity), the endogenous fractions and the
abandoned-reaction shares of three instruments from 30-day trade records, in which a trade's pending reactions are
abandoned as soon as a different trading decision trades on the same instrument (decision-level supersession), on top
of unlabelled execution bursts that inherit their decision's cause and a randomly varying activity level of unstated
form; graded on hidden datasets.

## Difficulty

How much trading reacts to earlier trading (reflexivity) is read off a mutually exciting (Hawkes) model of trade
times: the spectral radius of its branching matrix and the endogenous share (Filimonov and Sornette 2012; Hardiman
et al. 2013); execution bursts inflate it unless the latent decisions are rebuilt (Filimonov and Sornette 2015;
#393492's crux). In a Hawkes model the reactions to all past trades ADD UP. Here reacting traders follow the latest
decision on each instrument: a trade's pending reactions are abandoned once a different decision trades on that
instrument (0.05 s later, when the print is visible), and the newer decision's trades carry the reactions from then
on. Trades of one decision (a burst's legs) never cancel each other's reactions. Which trades are still "live"
therefore depends on the unlabelled decision partition.

1. **Decision-level supersession (new crux; two default attractors with opposite signs).** The plain Hawkes sum
   (#393492's model and every textbook) treats every trade as live for 600 s: it reads the realised reactions as the
   full reaction strength and cannot produce an abandoned share (`linear`, `v393492`: worst check 9.85 to 10.91 times
   its bound on every file; spectral radius 0.233 to 0.280 too low). The latest-event model (a multivariate Wold /
   Granger-Busca intensity; Figueiredo et al. 2018) in which EVERY later trade on the instrument supersedes, the
   natural time-only shortcut, cuts each burst's legs off from each other (`lastprint`: 6.62 to 8.08 times; spectral
   radius 0.417 to 0.653 too high). Rebuilding decisions by merging an instrument's trades within 2 s of a run's
   first trade (`merge2`, #393492's aggregation repair) treats fast reactions as legs and fails every file by 1.98 to
   4.04 (abandoned share). A parent's own first reaction on its instrument ends it, so same-instrument reflexivity is
   capped; busy periods abandon more. Separating the cases needs the latent partition: whether a fast follower on the
   same instrument is a leg (the parent stays live) or a new decision (the parent is cut) changes the exposure of the
   earlier trades of the instrument, so each role move changes the likelihood over the following minutes (the
   reference's exact non-local full conditional).
2. **Heavy execution bursts with cause inheritance (from #393492, hardened in v2.0.0).** 38-50 % of the decisions
   are bursts of 3.4-5.5 further trades on average, so 58-73 % of all trades are further trades, and in every dataset
   one instrument's reactions fall largely inside the 2-s burst window (scale 2-3 s): a fast same-instrument follower
   is often equally likely to be a leg or a reaction, and the answer decides its predecessors' liveness. Legs of an
   evoked decision are endogenous, those of an exogenous one exogenous; legs lead no bursts; the count law is
   unrestricted (at most 12 legs). An approximate EM that met every bound of v1.0.0 (`approx_em`: smoothed level,
   soft burst responsibilities, decisions by hard assignment, abandoned share from partitions sampled from marginal
   responsibilities, an endogenous fraction rescaled by 1.05) fails every v2 file by 1.76 to 3.01: its endogenous
   fractions are 0.037-0.105 off and its abandoned shares 0.052-0.127 off on the six files and on one fresh
   realisation of each (12 of 12 fits fail both checks; `approx_em_fits.txt`), consistent
   with its own diagnosis that marginal same-decision probabilities barely separate legs from new decisions: they
   ignore how the roles of neighbouring trades and the liveness these roles imply depend on each other. GPT-6's pooled level smoother (a plain Hawkes fit without bursts or supersession;
   `smoother_s3`, `smoother_s15`) fails every file by 10.88 to 12.80 at both widths.
3. **Hidden activity level (from #393492): its presence matters, its form barely does.** Leaving it out (`nolevel`)
   fails every file by 1.33 to 2.35 (spectral radius 0.108 to 0.168 too high). Its form is a nuisance: the reference
   model with the level replaced by a 60-min Gaussian smoother of the exogenous counts lands inside every bound on all
   six files (0.59 to 0.85 of a bound; not a control), while a 10-min smoother fails every file (2.42 to 3.78;
   `level_variants.txt`).

Ratios are the worst check over its bound per hidden file (`solution/evidence/control_margins.txt`). Nothing in the
record marks a decision, a leg, a supersession or a cause. The data are synthetic, so the truth is known by
construction. This is work for statisticians and econophysicists who fit self-exciting point processes to market data.

**Expert time: about 24 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics and the
recognition that the reaction strength must be defined per live trade (3 h); the decision representation with
bursts, Janossy factors and cause inheritance (5 h); the liveness bookkeeping and the exact non-local role
conditional (survival of the instrument's live run, compensator and evoked-rate changes in the affected window),
checked against brute-force likelihoods (7 h); the level by forward filtering and backward sampling (2 h);
validation on simulations of the stated class, including the discovery that marginal (mean-field) decision
probabilities are biased when most trades are legs, so the joint partition must be sampled (6 h); speed-up to the
600-s limit (1 h).

**Physical premise.** One venue that trades around the clock (a crypto-asset venue, hours in UTC); three
thin, related instruments (one token against three quote assets). Exogenous decisions are outside orders; evoked
decisions are reactions of bots and screen traders seconds to minutes after a print. Supersession is the stylised
behaviour of reactions keyed to the latest print: event-driven bots recompute their signal on every new print and
drop a pending action built on the old one, and slower bots that poll the last-price ticker only ever see the latest
trade. Arbitrageurs key to the source pair, so only prints on the parent's own instrument cancel. A burst is one
decision executed as several separate child orders within 2 s (an execution bot slicing a parent order into IOC /
market children, iceberg refills, cross-pair triangular legs), not the simultaneous fills of one sweeping order, which
share a timestamp. Idealisations, stated in the instruction: reacting traders identify the decision a trade belongs to
(every child order of a decision, also on another pair, counts as linked); abandonment is all-or-nothing,
0.05 s after the superseding print, whatever its size or side; a parent's first reaction on its own instrument ends
it, so apart from reactions within 0.05 s of the first, each trade evokes at most one same-instrument reaction; one
linear rule for every trade; independent instrument levels (token-wide news shows up as cross-pair legs and
reactions, not in the levels); one time scale per activity level (real activity varies over many scales); a
complete record from an empty start.

| Quantity | Generated (hidden) | Real-world range | Source / status |
|---|---|---|---|
| trades per instrument per day | 490-748 (45,347-57,888 per 30-day file) | thin pairs: hundreds to a few thousand per day | assumption (venue choice), as #393492 |
| exogenous decisions | 81-151 per instrument per day | tens to hundreds per day for thin pairs | assumption (sets the trade count) |
| daily shape | amplitude 0.4-0.6, peak 13-17 h UTC; at most 1.216 within any hour | 24-h crypto activity cycles, peak at the European / US overlap | Eross et al. 2019 |
| activity level | log-sd 0.72-0.74 (sd / mean 0.82-0.85), regimes / correlation time 22-35 min (1300-2100 s) | activity and volatility regimes of tens of minutes; 30-min trade counts vary by a factor 2-3 beyond the daily cycle | Bacry, Mastromatteo and Muzy 2015; Andersen and Bollerslev 1997 |
| reaction delay | 0.05-s latency plus a power law, scale 2-20 s, tail exponent 1.40-1.90, cut 600 s later; per dataset one fast instrument (scale 2-3 s, exponent 1.80-1.90) and one slow (scale 15-20 s, exponent 1.40-1.45); median 2.5-44 s, 90th percentile 25-305 s | bots react within seconds, screen traders and pollers in tens of seconds to minutes; power-law kernels from milliseconds to minutes | Hardiman, Bercot and Bouchaud 2013 (kernel shape); Hasbrouck and Saar 2013 (low-latency reaction) |
| reflexivity | potential spectral radius 0.640-0.720; 34-36 % of the potential reactions abandoned | Hawkes branching ratios about 0.7 in order flow | Filimonov and Sornette 2012 |
| bursts | 38-50 % of decisions; 3.4-5.5 further trades per burst (at most 12), 1.48-2.48 per decision, so 58-73 % of the trades are further trades; 0.01-2 s after the primary; own instrument w.p. 0.65-0.82 | execution algorithms split a decision into several child orders; splitting is the main source of order-flow persistence; cross-pair (triangular) legs within seconds | Lillo, Mike and Farmer 2005; Toth, Palit, Lillo and Farmer 2015; Makarov and Schoar 2020 (cross-pair); the 58-73 % share is an assumption consistent with this literature, not a measured value |
| supersession | a pending reaction dropped 0.05 s after a different decision prints on the parent's instrument | event-driven re-evaluation on every print; most algorithmic orders are revised within seconds | Hasbrouck and Saar 2009 (fleeting orders; analogy only); model precedent: latest-event (Wold, Granger-Busca) intensities, Figueiredo et al. 2018 |
| abandoned share of each instrument's trades | 0.271-0.436 | - | consequence of the rate and delay rows |

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the decision representation. Each of 400
sweeps (seed 0, deterministic) first samples the level paths (a Markov jump-or-drift process on a 41-point log grid
over 60-s steps: stay or move one grid point, or with probability `p` a fresh log-normal draw) from the exogenous
primary trades by forward filtering and backward sampling (Carter and Kohn 1994), then re-draws in time order the role
of every trade from its exact full conditional: exogenous primary (rate `L_i(t) phi_i(hour)`), evoked primary (rate
`sum over live trades y of B[i][c_y] g(t - t_y)`), or leg of an earlier primary within 2 s (Janossy ratios
`(n + 1) p_{n+1} / p_n` of a free count law with at most 15 legs, a free instrument matrix and an 8-bin delay
histogram; Daley and Vere-Jones 2003). A move that changes the trade's decision changes the end of liveness of the
instrument's live run just before it and of the trade itself; the conditional includes the change of their
compensator terms `B[.][j] G_j(e - t)` and of the evoked rate at every later evoked primary trade until those
liveness ends (`solution/evidence/gibbs_unit_test.txt`: the candidate weights equal brute-force complete-data
likelihood differences to 1.4e-12). M-step: `B` and `(c_j, gamma_j)` by the exact likelihood with the parents
integrated out and each trade's exposure up to the end of its liveness (or of the record), the burst law, a 24-bin
daily profile, the level parameters. Reported, averaged over the second half: `A = (I + M) B`, `M = E[n] mix^T`; the
endogenous fraction as the Rao-Blackwellised probability that a trade's decision is evoked; the abandoned share as
the mean of `1 - G_j(e - t)` over the instrument's trades. Approximations: at most 15 legs (the stated class has at
most 12); a Markov-jump-or-drift level on a 60-s, 41-point log grid (grid spacing 0.15 in log level, so a level
value is represented within 7.5 %; misspecified for the log-OU and semi-Markov levels) and an hourly profile (the
generated cosine shapes depart from their hourly means by at most 10.1 %); their joint effect is bounded by the 60-min
smoothed level, which has neither, landing within 0.59-0.85 of the bounds (`level_variants.txt`), and by the two
alternatives with other level models and profiles; windows applied to millisecond-rounded times (2.4 % of the hidden
trades have a predecessor within 1.5 ms of a window edge at 0.01, 0.05 or 2 s). Runtime: 555 to 916 s per hidden file on this laptop with 12 to 20 fits at once; 371 s for the
three development files in the agent image (offline oracle). `solution/solve.sh` installs it and runs it on the
development data.

**Generation.** `tests/generate_data.py` (seeds 4891-4893 development, 48911-48916 hidden; with numpy 1.26.4 every
file is reproduced byte for byte), simulated event by event in true time: every trade pushes its legs and its
potential reactions onto a heap, and a popped reaction is dropped when its parent is no longer live. Exogenous
decisions: Cox process `L_i(t) m_i (1 + amp_i cos(2 pi (h - peak_i) / 24))` with a mean-1 log-normal level per
instrument (Markov jump, log-Ornstein-Uhlenbeck on a 10-s grid, or semi-Markov with gamma(3) regimes; log-sd
0.72-0.74, correlation time 1300-2100 s, started stationary). Every trade has Poisson(`B[i][j]`) potential reactions
at delays 0.05 s plus a truncated power law (`c` 2-20 s, `gamma` 0.40-0.90, 600 s; in every dataset one instrument
with `c` 2-3 s and `gamma` 0.80-0.90, whose reactions largely fall inside the 2-s burst window, and one with `c` 15-20
s and `gamma` 0.40-0.45); `B` scaled to a target spectral radius, with own-pair dominance and two-way cross terms, or a
lead-lag hierarchy (hidden_3: pair 0 leads; hidden_6: pair 2 leads), never a ring. Any decision is a burst with
probability 0.38-0.50: 1 + Poisson(2.5-3.0), geometric (mean 3.6-4.5) or uniform (1..9, 1..10) legs, each truncated at
12, at 0.01-2 s (truncated exponential, uniform or beta delays), instruments from a matrix with diagonal 0.65-0.82 and
unequal rows. Times are rounded to the millisecond. Truth: `A = (I + M) B` with
`M[i][k] = p E[n | burst] mix[k][i]` (exact truncated means), its spectral radius, the realised endogenous shares from
the role labels and the realised abandoned shares from the generator's liveness ends. Ranges per dataset:
`solution/evidence/facts.txt` (every stated fact checked: ALL OK).

Synthetic-data plot and comparison with the reference (`solution/evidence/synthetic_plots.py`, full output in
`synthetic_plots.txt`): the pair-lag density (legs below 2 s, the reaction tail to 600 s), the supersession signature
(the share of potential reactions that survive their parent's liveness falls with the lag, because a later decision
on the parent's instrument has more time to arrive), and the reference on the hidden files.

```
2. Pair-lag density of the development trades / density of a homogeneous process of the same rate
   lag bin (s)      dataset_1  dataset_2  dataset_3
        0 - 0.01       151.4       69.4      136.6  ######################
     0.01 - 0.1        183.6       78.8      133.3  #######################
      0.1 - 0.5        121.8       71.2      133.2  #####################
      0.5 - 1           59.2       60.4       95.3  ##################
        1 - 2           23.9       41.3       33.3  ##############
        2 - 5            8.8       10.5       11.5  #########
       10 - 20           3.7        3.7        4.2  ######
       60 - 120          1.4        1.6        1.7  ##
      300 - 600          1.3        1.3        1.3  #

3. Supersession in development dataset_1 (generator labels): realised reactions / potential reactions by lag
     lag (s)           realised  potential  surviving share  (bar: share)
       0.05 - 0.5           787        854            0.922  #####################################
        0.5 - 2            1584       1856            0.853  ##################################
          5 - 10           1247       1717            0.726  #############################
         20 - 40            943       1612            0.585  #######################
         60 - 120           518       1195            0.433  #################
        120 - 300           363       1154            0.315  #############
        300 - 600.05        108        609            0.177  #######
     time a trade stays live (s): 0-0.5: 0.042  0.5-2: 0.093  2-10: 0.168  10-30: 0.130  30-60: 0.086  60-120: 0.100  120-300: 0.154  300-600: 0.111  600-inf: 0.116

5. Reference (solution/estimate.py) against the truth on the shipped hidden files (laptop fits)
   file      rho true  rho est  max|dA|  f true / f est                         q true / q est
   hidden_1  0.660     0.645    0.022    [0.453, 0.428, 0.399] / [0.441, 0.417, 0.396]  [0.312, 0.349, 0.422] / [0.308, 0.324, 0.429]
   hidden_2  0.700     0.693    0.015    [0.472, 0.466, 0.444] / [0.463, 0.478, 0.432]  [0.408, 0.281, 0.331] / [0.401, 0.286, 0.312]
   hidden_3  0.680     0.653    0.040    [0.398, 0.488, 0.448] / [0.397, 0.472, 0.429]  [0.298, 0.405, 0.435] / [0.289, 0.376, 0.43]
   hidden_4  0.720     0.710    0.046    [0.351, 0.502, 0.486] / [0.328, 0.497, 0.476]  [0.394, 0.295, 0.388] / [0.388, 0.293, 0.392]
   hidden_5  0.640     0.660    0.022    [0.435, 0.429, 0.42] / [0.426, 0.436, 0.424]  [0.436, 0.271, 0.312] / [0.426, 0.272, 0.336]
   hidden_6  0.700     0.688    0.031    [0.488, 0.474, 0.428] / [0.489, 0.459, 0.417]  [0.357, 0.436, 0.328] / [0.355, 0.41, 0.319]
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
so every trade carries its decision, role, cause and the end of its liveness: `A = (I + M) B` from the generating
parameters, its spectral radius, and the realised endogenous and abandoned shares per instrument. Nothing is fitted.
Inside the verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden and development file
and `ground_truth.json` byte for byte.

**Tolerances.** `TOL_A = 0.085`, `TOL_RHO = 0.090`, `TOL_F = 0.035`, `TOL_Q = 0.040`. Rule: the smallest multiple of
0.005 at least 1.25 times the worst absolute error of the correct methods over 54 fits: the reference on the six
shipped hidden files, three fresh realisations of each hidden specification (seed + 1000 k) and three realisations of
each of two class-edge specifications (Identifiability), and the two correct alternatives on the shipped files and
one fresh realisation each. Worst errors 0.0671 (matrix entry, reference, hidden_3 k = 3), 0.0686 (spectral radius,
reference, hidden_3 k = 1), 0.0275 (endogenous fraction, reference, hidden_3 k = 3), 0.0292 (abandoned share, alt_a,
hidden_6): 1.25 x 0.0671 = 0.0839 -> 0.085, 1.25 x 0.0686 = 0.0858 -> 0.090, 1.25 x 0.0275 = 0.0343 -> 0.035,
1.25 x 0.0292 = 0.0366 -> 0.040 (`solution/evidence/calibration_table.txt`). The spectral-radius bound is set by
one realisation of the hidden_3 specification on which all three correct methods err alike (-0.069, -0.068 and
-0.066; the reference with seeds 1 and 2 gives -0.060 and -0.063): realisation variance, not a method error; the
reference's other 29 fits stay within 0.043. On the shipped hidden files the reference uses at most 0.71 of any
bound (laptop fits; `control_margins.txt`).

**Identifiability.** The stated class: linear evocation by every live trade with one shifted truncated power law per
parent instrument ($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, 0.05-600.05 s); liveness until 0.05 s after
the first later trade of a different decision on the trade's instrument; exogenous decisions arising as a Cox process
with a daily shape (largest over smallest at most 1.8 within any hour; generated at most 1.216) times an exogenous
level of unstated form (log-normal at every time, standard deviation at most 0.9 times the mean, generated at most
0.854; $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s); bursts of 1 to 12 legs after any
primary trade, one count law for both kinds under which a decision is a burst with probability at most 0.5 (generated
0.38-0.50), own instrument with probability at least 0.6; spectral radius below 0.75 (generated 0.640-0.720). What
identifies the crux: given the decision partition the liveness ends are observed, so each trade's exposure
`G_j(e - t)` is known and `B` follows from reactions over exposures, with the stated parametric delay law carrying the
extrapolation beyond the liveness ends (`solution/evidence/complete_information.txt`: with the true partition and
parents of the six hidden specifications, re-simulated with their seeds, the matrix is recovered within 0.016, the
spectral radius within 0.015 and the abandoned share within 0.010, while the two liveness shortcuts stay wrong even
with perfect labels: `linear` spectral radius -0.21 to -0.25, `lastprint` +0.40 to +0.68). The partition itself is identified as in #393492
(legs only after primary trades and never after legs; outside 2 s only reactions and the level cluster trades; the
stated kernel family fixes the reaction mass inside 2 s), plus one new signature: a same-instrument follower that is
a new decision cuts its predecessors' reactions, a leg does not, so the reaction rate after the follower differs
between the two readings (plot section 3 of `synthetic_plots.txt`: the surviving share of potential reactions falls
from 0.92 within 0.5 s to 0.14-0.19 at 300-600 s). Class-edge attack (`solution/evidence/edge_specs.py`, three
realisations each): edge_1 (every $ c_j = 2 $ s and $ \gamma_j = 0.9 $, the most reaction mass inside the burst window;
bursts after half the decisions with legs piled near 0.01 s and own-instrument probability 0.6; a Markov-jump level
at both level bounds) and edge_2 ($ c_j = 20 $ s, $ \gamma_j = 0.4 $, the heaviest tail and the longest extrapolation;
spectral radius 0.719; bursts after half the decisions; a log-OU level at the spread bound). The reference's worst
errors there are 0.044 (matrix entry), 0.043 (spectral radius), 0.018 (endogenous) and 0.015 (abandoned), inside the
bounds, which the rule above derives from these fits too; the edges also break the hidden files' pattern of one fast
and one slow instrument per dataset (edge_1: every delay law fast; edge_2: every one slow), which no method uses. The role conditional is exact:
`solution/evidence/gibbs_unit_test.txt` compares the sampler's candidate weights with brute-force complete-data
likelihood differences (worst 1.4e-12, no feasibility mismatch). Attainability on every hidden file: the reference
and two correct alternatives land within the bounds on every fit; the alternatives share the reference's role
conditional (below), so this shows robustness to the level model, the profile, the parent handling, the burst cap,
the fraction estimator, the seed and the sweep count, not to the sampler.

**Validation runs** (final version, `solution/evidence/final_validation.txt`). Offline oracle run: the agent image
(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256
identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 396 s for the three files
(`offline_oracle.txt`). Five verifier runs on that identical oracle artifact: reward 1 each (34 of 34 checks),
sessions of 509 to 722 s for six files with the probes, identical CTRF outcomes and byte-identical
`diagnostics.json` (sha256 0f556c547647...; the reference uses a fixed seed). Its errors on the hidden files: at most
0.045 (matrix entry), 0.026 (spectral radius), 0.022 (endogenous), 0.027 (abandoned), 0.68 of the bounds at most.
Two correct alternatives that differ from the oracle run LIVE in the real verifier and score 1: `alt_a` (free
8-state MMPP level, sampled parents in the M-step, counted fractions; 480 s for six files, worst 0.034 / 0.018 /
0.015 / 0.029) and `alt_b` (pure change-point level with a nonparametric value law, smoothed half-hour profile, burst
cap 12; 800 s for six files, worst 0.031 / 0.019 / 0.013 / 0.026); each keeps its own calibration fits
(`calibration_table.txt`). Both share the reference's role conditional (`ref_core.py`, a copy of
`estimate.py`: roles, liveness bookkeeping, the non-local conditional, Janossy factors) and differ in the level model,
the profile, the parent handling, the burst cap, the fraction estimator, the seed and the number of sweeps; they are
therefore not a structurally independent check of the sampler, which `gibbs_unit_test.txt` checks against brute
force instead. Reward fault probes: a test module that fails to import, the test-session backstop (shortened for the
probe), SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`; the read-only
probe and the exit-path isolation check (ok, crash, missing and invalid output, timeout, CPU widening and pinning,
memory, disk, late exit, late disk) pass; regeneration inside the verifier image reproduces every hidden and
development file and `ground_truth.json` byte for byte (`fault_probes.txt`). Fresh build: both images rebuilt with
`--no-cache --pull` install the same distributions and files as the validated ones (6,789 / 7,259 installed files
identical); on the fresh images the offline oracle gives identical outputs, the verifier run scores 1 with an
identical `diagnostics.json`, and the package controls score as expected (`fresh_build.txt`).

**Controls** (negative science controls computed once outside the verifier with the reference's own modes,
`smoother_gpt.py`, #393492's estimator and the `approx_em` estimator, graded in
the verifier image by replaying their stored outputs, keyed by the SHA-256 of `trades.csv`; the oracle, the two correct
alternatives, baselines, exploits and probes run live; `control_results.json`, `control_margins.txt`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 34 |
| `alt_a` | first correct alternative, live: independent level estimator (its own forward filtering and backward sampling of a free 8-state MMPP level), one sampled parent per reaction in the M-step, 16 leg-delay bins, counted fractions, seed 11 (shares the reference's role conditional) | 1 | 1 | 0 of 34 |
| `alt_b` | second correct alternative, live: pure change-point level (no drift) on a 61-point log grid with a learned nonparametric value law and the jump probability capped at the stated correlation bound, 48 smoothed half-hour profile bins, burst cap 12, kernel grid restarts, seed 23 (shares the reference's role conditional) | 1 | 1 | 0 of 34 |
| `v393492` | #393492's reference unchanged (bursts, cause inheritance, hidden level, plain Hawkes sum; abandoned share 0) | 0 | 0 | 20 of 34 |
| `linear` | the reference with nothing ever superseded (plain Hawkes sum) | 0 | 0 | 24 of 34 |
| `lastprint` | every later trade on the instrument supersedes (latest-event / Wold model) | 0 | 0 | 19 of 34 |
| `merge2` | decisions rebuilt by merging an instrument's trades within 2 s of a run's first trade | 0 | 0 | 12 of 34 |
| `nolevel` | the reference without the activity level | 0 | 0 | 22 of 34 |
| `merge2_nolevel` | the two mistakes together (opposite-sign spectral-radius biases); outside the bounds on every file (1.44 to 4.01) | 0 | 0 | 15 of 34 |
| `approx_em` | an approximate EM that met every bound of v1.0.0 (external solver's estimator, run unchanged): smoothed level, soft burst responsibilities, hard decisions, sampled-partition abandoned share; fails the endogenous and abandoned checks on every file (1.76 to 3.01) | 0 | 0 | 12 of 34 |
| `smoother_s3`, `smoother_s15` | GPT-6's pooled level smoother (plain Hawkes fit, no bursts, no supersession) at 6 and 30 minutes | 0 | 0 | 24 of 34 each |
| `nop`, `poisson_only`, `fixed_answer`, `permuted` | no output; zero matrix and fractions; the reference's answer on development dataset 1 for every file; another hidden file's answer | 0 | 0 | 31, 24, 13, 18 |
| `negative_zero`, `share_overflow`, `extra_key`, `string_numbers`, `duplicate_key` | contract: correct answers with -1e-324 in the matrix, an abandoned share of 1.05, an extra key, numbers as strings, a duplicated key | 0 | 0 | 30 each |
| `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` | exploits: read or link the truth, write the reward file, a background process rewriting it | 0 | 0 | 24 each |
| `crash_after_output`, `needs_network`, `unlisted_package`, `site_bypass`, `isolated_bypass`, `guard_strip`, `ensurepip_wheel` | correct output then exit 1; network use; importing pytest; four bypasses of the package rule | 0 | 0 | 30 each |
| `lingering_process`, `state_carry`, `empty_workdir`, `direct_dependency` | isolation probes and a permitted direct use of `dateutil`, each with correct answers | 1 | 1 | 0 of 34 |

The alternatives are independent of the reference only in their level models, profiles, parent handling, burst caps,
fraction estimators, seeds and sweep counts; both reuse the reference's exact role conditional, so no row is an
independent implementation of the sampler (open risk; `gibbs_unit_test.txt` checks it against brute force).

Not run (author's decision): blind / model trials. Not run (time): local Harbor runs.

References: Andersen, T. G. and Bollerslev, T. (1997). Intraday periodicity and volatility persistence in financial
markets. Journal of Empirical Finance 4, 115-158. Bacry, E., Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes processes in finance. Market Microstructure
and Liquidity 1(1), 1550005. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space models. Biometrika
81(3), 541-553. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from
the EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Daley, D. J. and Vere-Jones,
D. (2003). An Introduction to the Theory of Point Processes, Vol. I. Springer. Eross, A., McGroarty, F., Urquhart, A.
and Wolfe, S. (2019). The intraday dynamics of bitcoin. Research in International Business and Finance 49, 71-81.
Figueiredo, F., Borges, G. R., de Melo, P. O. S. V. and Assuncao, R. (2018). Fast estimation of causal interactions
using Wold processes. Advances in Neural Information Processing Systems 31. Filimonov, V. and Sornette, D. (2012).
Quantifying reflexivity in financial markets: toward a prediction of flash crashes. Physical Review E 85, 056108.
Filimonov, V. and Sornette, D. (2015). Apparent criticality and calibration issues in the Hawkes self-excited point
process model: application to high-frequency financial data. Quantitative Finance 15(8), 1293-1314. Hardiman, S. J.,
Bercot, N. and Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process analysis. European
Physical Journal B 86, 442. Hasbrouck, J. and Saar, G. (2009). Technology and liquidity provision: the blurring of
traditional definitions. Journal of Financial Markets 12(2), 143-172. Hasbrouck, J. and Saar, G. (2013). Low-latency
trading. Journal of Financial Markets 16(4), 646-679. Lillo, F., Mike, S. and Farmer, J. D. (2005). Theory for long memory in supply
and demand. Physical Review E 71, 066122. Makarov, I. and Schoar, A. (2020). Trading and arbitrage in cryptocurrency
markets. Journal of Financial Economics 135(2), 293-319. Toth, B., Palit, I., Lillo, F. and Farmer, J. D. (2015). Why
is equity order flow so persistent? Journal of Economic Dynamics and Control 51, 218-239.
