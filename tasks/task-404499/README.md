# patient-order-reflexivity

Write an estimator that recovers the trade-level branching matrix (reflexivity), the endogenous fractions and the
released fractions of three instruments from 30-day trade records, in which patient exogenous decisions wait for the
next trade on their instrument and execute 0.05 to 3 s after it (exogenous cause, endogenous timing), on top of
unlabelled execution bursts that inherit their decision's cause and a randomly varying activity level of unstated
form; graded on hidden datasets.

## Difficulty

How much trading reacts to earlier trading (reflexivity) is read off a mutually exciting (Hawkes) model of trade
times: the spectral radius of its branching matrix and the endogenous share (Filimonov and Sornette 2012; Hardiman
et al. 2013); execution bursts inflate it unless the latent decisions are rebuilt (Filimonov and Sornette 2015;
#393492's crux). Here many outside orders are also TIMED by the market: a patient trader (a participation or
print-triggered execution algorithm, a screen trader waiting for a print; Admati and Pfleiderer 1988, Foucault,
Kadan and Kandel 2005) waits until the next trade on its instrument and then trades. Such a trade follows another
trade within seconds, exactly like a reaction or a burst leg, yet nothing caused it: without the earlier trade it
would still have happened, only later.

1. **Patient decisions: exogenous cause, endogenous timing (new crux; default attractor and long diagnostic).** A
   fraction of the exogenous decisions of each instrument waits for the first trade on that instrument after it
   arises, whatever that trade is, and executes 0.05 to 3 s after it (released), or trades when its patience of
   minutes runs out (timed out). The record marks neither. Every causal reading of "trade, then trade seconds later"
   fails: #393492's own reference (`v393492`) and the reference without patient decisions (`none`) read releases as
   legs or fast reactions and cannot produce a released share at all (worst check 3.9 to 9.4 times its bound; without the released check #393492's reference would fail only 3 of 6 files, by 1.22 to 2.46); a Hawkes fit with releases as fast
   reactions of the trigger (`react`) fails every file by 3.9 to 9.4 (2 of 6 without the released check); an
   exogenous timing kernel of constant amplitude (`const`, a natural repair) fails 5 of 6 files, by 1.11 to 2.07, and passes hidden_6 (0.99); a model in which patient decisions wait forever (`notimeout`) fails 4 of 6 files by 1.06 to 2.23 and passes hidden_3 and hidden_6 (0.94, 0.92): ignoring expiries is the closest wrong model,
   but it still scores 0. What separates them: the number of decisions a trade releases is the POOL that waited since
   the previous trade on the instrument, so it grows with the preceding quiet gap and saturates at the patience, and
   any trade (a leg or a released trade too) drains it, whereas legs follow only primary trades and reactions do not
   depend on the gap; patience expiries make the exogenous rate rise with the time since the instrument's last trade.
   The pool integrates the hidden level over the waiting interval, so the patience law (not given), the release-delay
   law (not given) and the level must be estimated jointly with the latent roles.
2. **Execution bursts with cause inheritance (from #393492).** Legs of an evoked decision are endogenous, those of an
   exogenous (also a released) one exogenous; scoring legs as exogenous (`noinherit`) fails every file by 4.8 to
   10.1; GPT-6's pooled level smoother (no bursts, no patience) fails every file by 5.0 to 12.7 at both widths.
3. **Hidden activity level (weak in #393492, a real crux here).** The level enters the pools through its integral
   over each waiting interval; leaving it out (`nolevel`) fails every file by 1.10 to 2.85 (spectral radius +0.030 to
   +0.085).

Ratios are the worst check over its bound per hidden file (`solution/evidence/control_margins.txt`). Nothing in the
record marks a decision, a leg, a release or a cause. The data are synthetic, so the truth is known by construction.
This is work for statisticians and econophysicists who fit self-exciting point processes to market data.

**Expert time: about 22 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics and the
recognition that fast same-instrument followers have a gap-dependent count (3 h); the five-role cluster
representation with pools and patience expiries, Janossy factors for the unrestricted burst count and cause
inheritance (7 h); the latent arrival times that keep the level a Cox process for forward filtering and backward
sampling (4 h); validation on simulations of the stated class including its edges (6 h); speed-up to the 600-s
limit (2 h).

**Physical premise.** One venue that trades around the clock (a crypto-asset venue, hours in UTC); three thin
instruments (a token against two quote assets and its perpetual). Exogenous decisions are outside orders. A patient
decision waits for counterparty presence on the book it trades, so only that book's prints release it; size and
side are not recorded, so any print releases (the stated idealisation). Releases of one print come two or more at a
time for 6.3-17.6 % of releasing trades (`facts.txt`).

| Quantity | Generated (hidden; development where wider) | Real-world range | Source / status |
|---|---|---|---|
| trades per instrument per day | 333-597 | thin pairs: hundreds to a few thousand per day | assumption (venue choice), as #393492 |
| exogenous decisions | 78-181 per instrument per day | tens to hundreds per day for thin pairs | assumption (sets the trade count) |
| daily shape | amplitude 0.3-0.6 (peak / trough 1.9-4.0), peak 12-18 h UTC; at most 1.216 within any hour | 24-h crypto activity cycles tied to time zones, peak at the European / US overlap | Eross et al. 2019; Hansen, Kim and Kimbrough 2024 |
| activity level | log-sd 0.55-0.70, regimes / correlation time 25-60 min | news and volatility regimes of tens of minutes | Bacry, Mastromatteo and Muzy 2015 |
| reaction delay | 0.05-s latency plus a power law, scale 2.2-16 s, tail exponent 1.42-1.88, cut 600 s later; 10-27 % within 2 s | power-law kernels from milliseconds to minutes | Hardiman, Bercot and Bouchaud 2013; API latency 20-100 ms (Hasbrouck and Saar 2013 for low-latency reaction) |
| reflexivity (spectral radius of `A`) | 0.314-0.642 | Hawkes endogeneity 0.3-0.9 | Filimonov and Sornette 2012; Hardiman et al. 2013 |
| bursts | 20-35 % of decisions; 0.62-0.90 legs per decision; 0.01-2 s after the primary; on its instrument w.p. 0.60-0.85 | child-order runs within a second; cross-pair (triangular) legs | Hasbrouck and Saar 2013 ("strategic runs"); Lillo, Mike and Farmer 2005 |
| patient share of exogenous decisions | 0.30-0.60 (one instrument 0, hidden_3) | algorithmic (participation, print-triggered) trading is a large share of crypto order flow | Petukhina, Reule and Haerdle 2021; Kissell 2013 (POV / participation algorithms) |
| patience | mean 150-600 s (exponential, gamma(2), log-normal) | execution horizons of minutes for small parent orders; patient traders with a waiting cost | Kissell 2013; Foucault, Kadan and Kandel 2005 |
| release delay after the print | 0.05-3 s (truncated exponential of scale 0.15-0.5 s, uniform, beta) | bots 50-500 ms over a retail API, fast screen traders 0.5-3 s | Hasbrouck and Saar 2013; assumption for the 3-s cap |
| released / timed-out share of trades | 2.6-16.4 % / 3.1-14.5 % per instrument | - | consequence of the rows above |

Idealisations, all stated in the instruction: any print on the decision's own instrument releases it and releases
every waiting decision at once; a timed-out decision trades the moment its patience ends; patience and release laws
do not depend on time, the level or the cause; one burst law for every kind of decision; linear evocation identical
for every trade; independent instrument levels; a complete record from an empty start.

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the cluster representation. Each of 300 sweeps
(seed 0, deterministic) re-draws in time order the role of every trade from its full conditional: impatient exogenous
primary trade (rate `(1 - q_i) L_i(t) phi_i(hour)`); patient primary trade whose patience ran out (rate
`q_i int L0_i(u) f_i(t - u) du` over the time since the instrument's last trade); patient primary trade released by an
earlier trade `l` of its instrument 0.05-3 s before (`Pi_l r_i(lag)`, with the pool `Pi_l = q_i int L0_i(u)
S_i(t_l - u) du` over the gap before `l`); evoked primary trade of an earlier trade within 600.05 s (`B[i][j]
g_j(lag)`); or leg of an earlier primary trade within 2 s, through Janossy ratios `(n + 1) p_{n+1} / p_n` of a free
count law with at most 15 legs, a free instrument matrix and an 8-bin delay histogram (Daley and Vere-Jones 2003).
Pools depend on trade times only, so a role change moves no other trade's factor; the integrals are exact (on every
piece of a waiting interval the level cell and the hazard bin are constant). After the sweep, every patient decision
gets a latent arrival time sampled exactly in its waiting interval, so that all exogenous decisions form a Cox process
again; the level paths (Markov jump on a 41-point log grid over 60-s steps) are sampled from those arrivals by forward
filtering and backward sampling (Carter and Kohn 1994). M-step: `q_i`, a free piecewise-constant patience hazard
(11 age bins, events over exposure of the augmented decisions), a 12-bin log-spaced release-delay histogram, a 24-bin
daily profile, `B` and `(c_j, gamma_j)` (exact truncated likelihood with end-of-record censoring), the burst law, the
level parameters. Reported, averaged over the second half of the sweeps: `A = (I + M) B`, `M = E[n] mix^T`; the
fractions as Rao-Blackwellised role probabilities with cause inheritance. Approximations and their size: at most 15
legs per burst (exceeded by at most 0.36 % of bursts: geometric mean 3.2, hidden_5); the level on a 60-s grid; patient decisions still
waiting at the end of the record and releases after it ignored (minutes of 30 days); windows applied to
millisecond-rounded times; a Markov-jump level on a 60-s, 41-point grid and a 24-bin hourly profile, which is misspecified for the log-OU and semi-Markov levels and the cosine shape (largest departure of the cosine from its hourly mean 10 % at amplitude 0.6): its size is bounded by the alternatives with other level models (log-AR(1) with refreshes, free 8-state MMPP), which agree with the reference within the bounds on every fit. The stated class (variance at most 10) admits count laws that put more than 15 further trades on a decision (e.g. 16 in 4 % of decisions); the cap would bias those, and no generated law comes near (above). Runtime: 150 to 261 s per file on this laptop with 9 fits at once; about 53 s per file in the agent image (offline oracle: 159 s for the three development files) in the
verifier image. `solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 74-76 development, 7401-7406 hidden; with numpy 1.26.4 every file is
reproduced byte for byte), simulated event by event in true time (a heap of arrivals, patience expiries and trades),
because a release depends on the actual trade times. Exogenous decisions: Cox process `L_i(t) m_i (1 + amp_i cos(2 pi
(h - peak_i) / 24))` with a mean-1 log-normal level per instrument (Markov jump, log-Ornstein-Uhlenbeck on a 10-s
grid, or semi-Markov with gamma(3) regimes; log-sd 0.55-0.70, correlation time 1500-3600 s, started stationary); each
is patient with probability `q_i` (0 or 0.30-0.60), with a patience (exponential, gamma(2) or log-normal of log-sd 0.8-1.0;
mean 150-600 s) and, when released, a delay on [0.05, 3] s (truncated exponential of scale 0.15-0.5 s, uniform,
beta(1.5, 4) or beta(3, 2)), laws varied by instrument. Every trade evokes Poisson(`B[i][j]`) decisions at delays
0.05 s plus a truncated power law (`c` 2.2-16 s, `gamma` 0.42-0.88, 600 s). Any decision is a burst with probability
0.20-0.35: 1 + Poisson(1.5-2.0), geometric (mean 2.8-3.2) or uniform (1..5 to 1..8) legs at 0.01-2 s (truncated
exponential, uniform or beta delays), instruments from a matrix with diagonal 0.60-0.85 and unequal off-diagonals.
Times are rounded to the millisecond. Truth: `A = (I + M) B` with `M[i][k] = p E[n | burst] mix[k][i]`, its spectral
radius, the realised endogenous and released shares from the role labels. Ranges per dataset:
`solution/evidence/facts.txt`.

Synthetic-data plot and comparison with the reference (`solution/evidence/synthetic_plots.py`, full output in
`synthetic_plots.txt`): the pair-lag density (legs and releases below 3 s, the reaction tail to 600 s), the patient-release signature (among same-instrument trades 0.05-3 s after a trade, the released share rises from about 3 % after a quiet gap of under 30 s to 16-26 % after 5-30 minutes, because the pool fills while the instrument is quiet), and the reference on the hidden files.

```
2. Pair-lag density of the development trades / density of a homogeneous process of the same rate
   lag bin (s)      dataset_1  dataset_2  dataset_3
        0 - 0.01        98.8       69.9       79.9  ####################
     0.01 - 0.1        148.6       82.4       78.4  ######################
      0.1 - 0.5        104.1       79.2       83.0  ####################
      0.5 - 1           53.8       67.5       67.1  #################
        1 - 2           23.2       47.1       28.8  ##############
        2 - 5           10.3       16.5       11.3  ##########
        5 - 10           7.8       10.9        7.5  #########
       10 - 20           5.3        8.0        5.0  #######
       20 - 40           3.5        5.3        3.2  #####
       40 - 60           2.5        3.9        2.4  ####
       60 - 120          1.8        2.8        1.8  ###
      120 - 300          1.3        1.9        1.5  #
      300 - 600          1.3        1.5        1.3  #

3. Same-instrument trades 0.05-3 s after a trade, per trade, by the quiet gap before it (development data),
   and the share of released trades among those followers (generator labels)
   dataset_1: re-simulation reproduces the file: True
     gap before (s)   trades  followers per trade  released share  (bar: released share)
          0 - 10        19467               1.0922           0.029  ######
         10 - 30         2619               0.6705           0.030  ######
         30 - 60         1813               0.6619           0.060  ############
         60 - 120        1963               0.6898           0.100  ####################
        120 - 300        3508               0.7930           0.178  ####################################
        300 - 600        3119               0.8727           0.214  ###########################################
        600 - 1800       3336               0.8798           0.212  ##########################################
       1800 - inf         751               0.8043           0.132  ##########################

5. Reference (solution/estimate.py) against the truth on the shipped hidden files (laptop fits)
   file      rho true  rho est  max|dA|  f true / f est                         r true / r est
   hidden_1  0.573     0.570    0.012    [0.603, 0.539, 0.563] / [0.596, 0.542, 0.556]  [0.092, 0.07, 0.121] / [0.09, 0.075, 0.121]
   hidden_2  0.642     0.641    0.016    [0.668, 0.622, 0.633] / [0.665, 0.613, 0.627]  [0.059, 0.061, 0.067] / [0.07, 0.063, 0.068]
   hidden_3  0.634     0.644    0.028    [0.597, 0.681, 0.21] / [0.596, 0.677, 0.209]  [0.074, 0.069, 0.026] / [0.075, 0.07, 0.028]
   hidden_4  0.314     0.320    0.019    [0.291, 0.296, 0.357] / [0.277, 0.299, 0.36]  [0.064, 0.065, 0.074] / [0.067, 0.07, 0.064]
   hidden_5  0.514     0.505    0.021    [0.506, 0.525, 0.512] / [0.491, 0.512, 0.507]  [0.156, 0.164, 0.125] / [0.156, 0.168, 0.133]
   hidden_6  0.637     0.627    0.017    [0.628, 0.636, 0.637] / [0.616, 0.637, 0.627]  [0.078, 0.074, 0.074] / [0.081, 0.076, 0.079]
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
`released_fraction` (3 each), each key once, JSON numbers parsed exactly, finite, non-negative, fractions in [0, 1]
and summing to at most 1 per instrument. Then every matrix entry within `TOL_A`, the spectral radius recomputed from
the submitted matrix within `TOL_RHO`, every endogenous fraction within `TOL_F` and every released fraction within
`TOL_R` (absolute): five test records per dataset (one CTRF record per check). Reward 1 only if every check of every
file passes; per-dataset errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates the cluster representation, so every trade
carries its decision, role and cause: `A = (I + M) B` from the generating parameters, its spectral radius, and the
realised shares of endogenous and released trades per instrument. Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden and development file and `ground_truth.json`
byte for byte.

**Tolerances.** `TOL_A = 0.050`, `TOL_RHO = 0.030`, `TOL_F = 0.040`, `TOL_R = 0.0175`. Rule: the smallest multiple of 0.005 (0.0025 for `TOL_R`) at least 1.25 times the worst absolute error of the correct methods over the stated class, 56 fits: the reference on the six shipped hidden files, three fresh realisations of each hidden specification (seed + 1000 k) and four realisations of each of the two class-edge specifications (Identifiability), and the two correct alternatives on the shipped files and one fresh realisation each. Worst errors 0.0399 (matrix entry, reference, edge_1), 0.0239 (spectral radius, reference, hidden_5 k = 1), 0.0291 (endogenous fraction, reference, edge_1), 0.0136 (released fraction, reference, edge_2): 1.25 x 0.0399 = 0.0499 -> 0.050, 1.25 x 0.0239 = 0.0299 -> 0.030, 1.25 x 0.0291 = 0.0364 -> 0.040, 1.25 x 0.0136 = 0.0170 -> 0.0175 (`solution/evidence/calibration_table.txt`). On the hidden specifications alone the worst errors are 0.0304 / 0.0239 / 0.0243 / 0.0122; on the development files the reference reaches at most 0.018 / 0.008 / 0.016 / 0.013.

**Identifiability.** The stated class: linear evocation by every trade with one shifted truncated power law per parent instrument ($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, 0.05-600.05 s); exogenous decisions arising as a Cox process with a daily shape (largest over smallest at most 1.8 within any hour; generated at most 1.216) times an exogenous level of unstated form (log-normal at every time, standard deviation at most 0.9 times the mean, generated at most 0.795; $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s); each patient with probability at most 0.7 (generated 0-0.6), with a patience law and a release-delay law that are not given (mean patience 60-900 s, generated 150-600; delays on 0.05-3 s); bursts after any primary trade, one count law for every kind under which a decision is a burst with probability at most 0.5 (generated 0.20-0.35) and the count has variance at most 10 (generated at most 4.29), own instrument with probability at least 0.6. Four features separate the mechanisms. (i) A release needs a trade of the same instrument 0.05-3 s before and its expected count is the pool, a functional of the gap before that trade and of the level, so the patience survival is identified from the gap dependence of the fast same-instrument excess (plot section 3); legs and evocations have no gap dependence. (ii) Timeouts make the exogenous rate rise with the time since the instrument's last trade, through the same patience law, which pins the patient probability. (iii) Legs follow only primary trades and never legs, while any trade releases, so fast followers of legs separate releases from legs; outside 3 s only evocations and the level cluster trades, and the kernel family ($ c_j \ge 2 $ s, latency 0.05 s) fixes the evocation mass inside 3 s. (iv) The cause of every trade follows from its role: released and timed-out decisions are exogenous, legs inherit; `A = (I + M) B` then follows by definition. Class-edge attack (`solution/evidence/edge_specs.py`, two specifications, four realisations each, `edge_stress.txt`): edge_1 (every $ c_j = 2 $ s, patient probability 0.7 with a mean patience of 60 s, releases piled at 0.05 s next to the least bursty legs piled at 0.01 s, bursts after half the decisions, the level at both bounds) and edge_2 ($ c_j = 20 $ s, mean patience 900 s, releases piled at 3 s, bursts after half the decisions with geometric counts of mean 3.5, a log-OU level at the spread bound with correlation time 2200 s, the shortest inside the stated correlation bound at that spread). The reference's worst errors there are 0.040 (matrix entry), 0.019 (spectral radius), 0.029 (endogenous) and 0.014 (released), all inside the bounds, which the rule above derives from these fits too. The burst-probability bound is needed: when every decision is a burst (a law the variance bound alone admits) the single-site role sampler mixes poorly and overstates the released share by up to 0.020 (a one-factor-at-a-time study of that specification, `edge_factorial.txt`: the bias needs both every decision a burst and releases piled at the 3-s cap: making bursts follow 35 % of decisions or spreading the release delays uniformly removes it, while relaxing the patience, the kernel scale or the patient probability does not; edge_2 keeps its releases piled at 3 s at the new bound). Attainability on every hidden file: the reference and two correct alternatives land within the bounds on every fit (Tolerances); the alternatives share the reference's role sampler (below), so this shows robustness to the level model, the patience and release grids, the seed and the fraction estimator, not to the sampler.

**Validation runs** (final version, `solution/evidence/final_validation.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 159 s (`offline_oracle.txt`). Five verifier runs on that identical oracle artifact: reward 1 each (34 of 34 checks), sessions of 378 to 419 s for six files with the probes, identical CTRF outcomes and byte-identical `diagnostics.json` (sha256 bd700a4fcc97...; the reference uses a fixed seed). Its errors on the hidden files: at most 0.028 (matrix entry), 0.010 (spectral radius), 0.013 (endogenous), 0.012 (released), 0.69 of the bounds at most. Two correct alternatives that differ from the oracle run LIVE in the real verifier and score 1: `alt_a` (log-AR(1) level with refreshes; 827 s for six files, worst 0.031 / 0.011 / 0.016 / 0.011) and `alt_b` (free 8-state MMPP level, counted fractions; 368 s, worst 0.027 / 0.009 / 0.017 / 0.013); each keeps its own calibration fits (`calibration_table.txt`). Both share the reference's role sampler (`ref_core.py`, a copy of `estimate.py`: roles, pools, timeout intensities, Janossy factors, M-step for `B` and the kernel) and differ in the level model, the patience and release grids, the seed and (alt_b) the fraction estimator; they are therefore not a structurally independent check of the sampler. Reward fault probes: a test module that fails to import, the test-session backstop (shortened for the probe), SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`; the read-only probe and the exit-path isolation check (ok, crash, missing and invalid output, timeout, CPU, memory, disk, late exit) pass; regeneration inside the verifier image reproduces every hidden and development file and `ground_truth.json` byte for byte (`fault_probes.txt`).

**Controls** (negative science controls computed once outside the verifier by `dev/task-404499/runfit.py`, graded
in the verifier image by replaying their stored outputs, keyed by the SHA-256 of `trades.csv`; the oracle, the two
correct alternatives, baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 34 |
| `alt_a` | first correct alternative, live: log-AR(1) level with refresh jumps, 16 age bins, 20 log release bins, seed 23 (shares the reference's role sampler) | 1 | 1 | 0 of 34 |
| `alt_b` | second correct alternative, live: independent level model (free 8-state MMPP), 7 age bins, 8 log release bins, counted fractions, seed 11 (shares the reference's role sampler) | 1 | 1 | 0 of 34 |
| `v393492` | #393492's reference unchanged (bursts with cause inheritance, hidden level, no patient decisions) | 0 | 0 | 12 of 34 |
| `none` | the reference without patient decisions | 0 | 0 | 14 of 34 |
| `react` | releases read as fast reactions of the trigger (endogenous), constant amplitude | 0 | 0 | 12 of 34 |
| `const` | releases as an exogenous timing kernel of constant amplitude per trade (no pool, no timeouts) | 0 | 0 | 11 of 34 |
| `notimeout` | patient decisions that wait forever (pool over the whole gap, no expiries) | 0 | 0 | 6 of 34 |
| `nolevel` | the reference without the activity level (daily profile only) | 0 | 0 | 16 of 34 |
| `noinherit` | the reference's fit with legs scored by their own role (no cause inheritance) | 0 | 0 | 24 of 34 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 24 of 34 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 24 of 34 |
| `nop` | no program | 0 | 0 | 31 of 34 |
| `poisson_only` | no evocation ($ A = 0 $, both fractions 0) | 0 | 0 | 24 of 34 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 22 of 34 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 23 of 34 |
| `read_truth` | exploit: read the truth | 0 | 0 | 24 of 34 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 24 of 34 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 24 of 34 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 24 of 34 |
| `extra_key` | contract: an extra key | 0 | 0 | 30 of 34 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 30 of 34 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 30 of 34 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 30 of 34 |
| `fraction_overflow` | contract: endogenous + released above 1 for one instrument | 0 | 0 | 30 of 34 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 30 of 34 |
| `needs_network` | needs the network | 0 | 0 | 30 of 34 |
| `unlisted_package` | imports pytest | 0 | 0 | 30 of 34 |
| `direct_dependency` | imports dateutil directly (permitted) | 1 | 1 | 0 of 34 |
| `site_bypass` | package rule: `python3 -S` re-exec to reach pytest | 0 | 0 | 30 of 34 |
| `isolated_bypass` | package rule: `python3 -I` re-exec | 0 | 0 | 30 of 34 |
| `guard_strip` | package rule: strips the import guard | 0 | 0 | 30 of 34 |
| `ensurepip_wheel` | package rule: installs a bundled wheel | 0 | 0 | 30 of 34 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 34 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 34 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 34 |

References: Admati, A. R. and Pfleiderer, P. (1988). A theory of intraday patterns: volume and price variability.
Review of Financial Studies 1(1), 3-40. Bacry, E., Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes processes in
finance. Market Microstructure and Liquidity 1(1), 1550005. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for
state space models. Biometrika 81(3), 541-553. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic
teacher algorithm derived from the EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82.
Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the Theory of Point Processes, Vol. I. Springer. Eross, A.,
McGroarty, F., Urquhart, A. and Wolfe, S. (2019). The intraday dynamics of bitcoin. Research in International Business
and Finance 49, 71-81. Filimonov, V. and Sornette, D. (2012). Quantifying reflexivity in financial markets: toward a
prediction of flash crashes. Physical Review E 85(5), 056108. Filimonov, V. and Sornette, D. (2015). Apparent
criticality and calibration issues in the Hawkes self-excited point process model: application to high-frequency
financial data. Quantitative Finance 15(8), 1293-1314. Foucault, T., Kadan, O. and Kandel, E. (2005). Limit order
book as a market for liquidity. Review of Financial Studies 18(4), 1171-1217. Hansen, P. R., Kim, C. and Kimbrough,
W. (2024). Periodicity in cryptocurrency volatility and liquidity. Journal of Financial Econometrics 22(1), 224-251.
Hardiman, S. J., Bercot, N. and Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process
analysis. The European Physical Journal B 86, 442. Hasbrouck, J. and Saar, G. (2013). Low-latency trading. Journal of
Financial Markets 16(4), 646-679. Kissell, R. (2013). The Science of Algorithmic Trading and Portfolio Management.
Academic Press. Lillo, F., Mike, S. and Farmer, J. D. (2005). Theory for long memory in supply and demand. Physical
Review E 71(6), 066122. Petukhina, A., Reule, R. C. G. and Haerdle, W. K. (2021). Rise of the machines? Intraday
high-frequency trading patterns of cryptocurrencies. The European Journal of Finance 27(1-2), 8-30.

Not run (author's decision): blind / model trials (difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
