# common-shock-contagion

Write an estimator that recovers, from 30-day trade records of three instruments, the expected number of trading decisions evoked by one trade, the decision-level reflexivity, the endogenous fractions and the share of each instrument's trades that belong to decisions placed by unobserved common triggers, modelled as a Hawkes process of trading decisions in which common shocks place near-simultaneous exogenous decisions on several instruments, with unlabelled execution bursts whose trades inherit the cause of their decision and a randomly varying activity level of unstated form, graded on hidden datasets.

## Difficulty

Co-movement of related markets has two sources: contagion (activity on one market triggers activity on another, the
mutually exciting part of a Hawkes model) and common shocks (one outside event moves several markets at once). The two
have different consequences and are routinely confused: cojumps cannot be fitted by cross-excitation alone (Bormetti
et al. 2015; Ait-Sahalia, Cacho-Diaz and Laeven 2015). Here the record shows only trade times and instruments. A
decision is executed as one trade or as a burst (follow-on trades within 2 s, any instrument); background decisions
follow a Cox process with a hidden activity level; every trade evokes decisions (`B[i][j]`, truncated power-law
delays); and unobserved triggers place one decision on each of two or three instruments within 5 s. The triggers
arrive at a hidden, strongly varying rate (active periods of minutes separated by idle periods of about an hour) and
each instrument has its own lag law (the instruments are reached at different typical offsets, 0-1.5 s, 1-3.2 s and
2.5-5 s, in a dataset-specific order). Five features stand between the record and `B`, the decision-level reflexivity
`R = rho(B (I + C))`, the endogenous shares and the common-shock shares (worst check / tolerance per shipped hidden
file in parentheses, `solution/evidence/control_margins.txt`):

1. **Common shocks.** Any Hawkes fit without a common-shock layer (#393492's model with bursts and level exact) reads
   the trigger decisions as fast cross-excitation (`nonews`, 9.0 to 18.8 on all six files); merging near-coincident pairs of different
   instruments into shocks removes genuine fast reactions too (the stated kernel puts 22 to 45 % of the reaction mass
   inside 5 s; windows of 0.5, 1 and 5 s: 3.7 to 25.6, all six files each). Separating the two needs a latent partition of the exogenous
   decisions into trigger clusters whose trigger times are latent continuous points, integrated out of each cluster's
   likelihood; moving one decision into or out of a cluster changes a partner's label.
2. **Hidden trigger-rate path (the default attractor).** The natural model is a homogeneous Poisson stream of
   triggers. Here triggers come in active periods (mean 4 to 8.3 min, 8 to 13.5 times the mean rate) separated by idle
   periods (mean 46 to 67 min). During an active period the decisions of successive triggers follow each other within
   the reaction kernel's range, so a constant-rate model reads them as contagion: the reference with a constant
   trigger rate (`constnu`) fails every file (1.9 to 4.3). Smoothing the rate with a moving window does not repair it: the best
   window depends on the length of the active periods, which differs between files, and every fixed window fails some
   file (`natfix600`, `natfix900`, `natfix1200`: 5, 4 and 3 of the six files fail, up to 2.29, 1.58 and 1.97). The reference samples the rate path as a latent jump
   process from the trigger clusters (forward filtering, backward sampling).
3. **Instrument-specific trigger lags.** With one pooled lag law, the siblings of a trigger, which arrive 1 to 4 s
   apart in a fixed direction, look like one-directional fast contagion (`pooledlag`, 5 of 6 files, up to 1.81). Together, features 2
   and 3 are what a homogeneous-trigger, one-lag-law model misses: the same reference with both (`v1ref`, 4.3 to 11.8) and
   the program with which claude-opus-5-5 [low] solved version 1.0 of this task (`claude_v100`,
   `solution/evidence/prior_winner.py`, verbatim: 4.4 to 11.3) fail every file.
4. **Bursts with cause inheritance (from #393492).** Ignoring bursts (`noburst`, 8.2 to 14.5) or scoring follow-on
   trades of evoked decisions as exogenous (`noinherit`, 7.4 to 12.0) fails.
5. **Hidden persistent activity level** (a nuisance here): `nolevel` fails 3 of the six files (up to 1.73); GPT-6's pooled level smoother (no
   bursts, no shocks) fails at both widths (10.8 to 20.5).

Nothing in the record marks a decision, a trigger or a cause. The data are synthetic, so the truth is known by
construction. This is work for statisticians and econophysicists who fit self-exciting point processes to market data.

**Expert time: about 28 hours** for a statistician who already fits Hawkes processes by EM: diagnostics and the latent
structure (3 h); the decision representation with bursts and inherited cause (5 h); the common-shock layer: cluster
likelihood with the trigger time integrated out and one lag law per instrument, pair formation and dissolution moves
that keep the label update reversible, the set law (6 h); the latent trigger-rate path and the level path by forward
filtering, backward sampling (6 h); validation on simulations of the stated class, including rate paths at the edge of
the stated bounds (5 h); speed-up to the 600-s limit (3 h).

**Physical premise.** One exchange trading around the clock (a crypto-asset venue), three thin related pairs
(32,216 to 34,277 trades in 30 days; 328 to 406 trades per instrument per day). The common triggers are the basket
slices of one dominant cross-pair rebalancer per dataset (or one shared execution engine): timer-driven active periods
with randomised start times (used to avoid being front-run, so the periods follow neither the price nor the activity
level), within which slices are sent at random times. Each slice sends one order to each pair it rebalances, on a
staggered per-pair schedule: each pair's order in its own time slot with independent jitter from polling, quote refresh
and network latency; the slot does not depend on which other pairs are in the slice, and neighbouring slots overlap, so
two pairs can arrive in reversed order. A slice that touches one pair only is indistinguishable from a background
decision and counts as one. `B` is the effective average response of the venue's trading activity to a trade, not
price impact.

| Quantity | Generated | Real-world range | Source / status |
|---|---|---|---|
| background decisions | 34 to 66 per day per instrument | thin pairs: tens to hundreds of decisions per day | assumption (sets the trade count) |
| common triggers | 50.6 to 82.0 per day, each on 2 or 3 pairs (all three with probability 0.2 to 0.55); 35 to 63 % of the exogenous decisions, 14.9 to 37.5 % of the trades | algorithmic cross-pair trading; a common component dominates crypto order flow | Makarov and Schoar 2020 (common component of signed order flow); Bormetti et al. 2015 and Ait-Sahalia et al. 2015 for the existence of common shocks only; rate and share are assumptions |
| trigger active periods | mean 4 to 8.3 min, mean idle 46 to 67 min, 19 to 29 periods per day, 2.0 to 3.1 slices per period (mean slice spacing 78 to 177 s), 8 to 13.5 times the mean rate inside a period | execution algorithms slice a parent order over a horizon | Almgren and Chriss 2001 (slicing a parent order over a horizon only); horizon, slices per period and idle lengths are assumptions |
| trigger lags | pair-specific slots with independent jitter: first pair 0 to 1.5 s, second 1.0 to 3.2 s, last 2.5 to 5 s after the trigger (truncated exponential, uniform or beta laws; order of the pairs dataset-specific) | REST order submission with per-endpoint rate limits of a few requests per second, plus polling and quote refresh | assumption |
| daily shape | amplitude 0.3-0.9, peak 12-18 h; at most 1.70 within any hour | strong cycles of thin pairs quoted in one regional currency | Andersen and Bollerslev 1998; the rebalancer runs around the clock (no daily cycle) |
| activity level | log-sd 0.60-0.75, regimes / correlation time 25-60 min | instrument-specific attention regimes (listings, promotions, community activity) | Bacry et al. 2015 |
| reaction delay | power law, scale 2.2-16 s, tail exponent 1 + gamma = 1.40-1.88, cut at 600 s; 22 to 45 % within 5 s | liquid futures: tail exponent about 1.1-1.2 from sub-millisecond lags | Hardiman et al. 2013; slower reactors of thin pairs (seconds to minutes) are an assumption |
| bursts | 20-35 % of decisions; 1 + Poisson(1.5-2), geometric (mean 2.8-3.2) or uniform (1..5, 1..6) follow-on trades | algorithmic order runs and sub-second child-order slicing | Hasbrouck and Saar 2013 |
| follow-on legs | 15-40 % on another instrument | cross-instrument hedge legs | assumption |
| `B` | diagonal 0.138-0.326, cross 0-0.120 | cross-instrument lead-lag | Huth and Abergel 2014 |
| `R` | 0.385-0.561 | branching ratios 0.3 to 0.8 | Filimonov and Sornette 2012; Hardiman et al. 2013 |
| endogenous share | 0.36-0.63 | 0.3-0.8 | Filimonov and Sornette 2012 |

Idealisations, all stated in the instruction or within its bounds: a trigger places exactly one decision per pair and
has no size; active and idle periods have exponential lengths, and slices fall at Poisson times within an active period
(real slices are closer to evenly spaced; the mean spacing here is 78 to 177 s), so some active periods have no slice;
idle periods have none; linear excitation; a burst law independent of the cause, the level and time; independent
instrument levels; parameters fixed over the 30 days; no weekly cycle; a complete record.

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure. Each of 300 sweeps
(fixed seed, deterministic) samples the level paths (a Markov jump process on a 41-point log grid over 60-s steps,
keep-or-redraw from a log-normal prior; forward filtering, backward sampling, Carter and Kohn 1994), then re-draws in
time order the label of every trade from its full conditional: background primary trade; follow-on trade of an
earlier primary trade within 2 s (Janossy-density ratios of a free count law $ p_n $ for at most 15 follow-on trades,
Daley and Vere-Jones 2003, the stated instrument law with one stay probability, and an 8-bin delay histogram); evoked
by an earlier trade within 600 s with weight `B[i][j] g_j(lag)`; joining an existing trigger cluster (no member on
its instrument, all members within 5 s) with weight `pi(S + i) I(C + k) / (pi(S) I(C))`; or forming a new pair with a
background primary trade of another instrument within 5 s with weight `nu(t_k) pi({i, j}) I({k, l}) / (L_j s_j)(t_l)`.
Here `I(C) = int prod_m d_{i_m}(t_m - tau) d tau` is the cluster's likelihood with the trigger time `tau` integrated
out, with one lag law `d_i` per instrument (10-bin histograms on [0, 5] s; piecewise-constant integrand, exact), `pi`
the law of the instrument set and `nu(t)` the trigger rate of a Cox cluster process (Daley and Vere-Jones 2003). The
rate path is `nu(t) = nu0 V(t)`, `V` a second Markov jump process on the 41-point grid over 60-s steps whose redraw law
is free (estimated from the visited values) and whose jump probability is estimated, sampled each sweep by forward
filtering, backward sampling from the cluster times (earliest member), mean of `V` normalised to 1. A trade leaving a
pair returns its partner to the background, so the move set is symmetric. M-step: `B` by counting children over the
parents' kernel mass, the kernel `(c_j, gamma_j)` by the exact truncated likelihood within the stated ranges, the
burst law, a 24-bin daily profile, the level parameters, the rate path's parameters, `pi` and the `d_i` (each
cluster's `tau` drawn from its conditional). Reported: averages over the second half of the sweeps;
`R = rho(B (I + C))` with `C[k][j] = E[n] q[j][k]`; both fractions Rao-Blackwellised over the label choice. Half a
pseudo-child per response entry keeps an entry from sticking at 0. Approximations: a 24-bin piecewise-constant daily
profile (within an hour the generated cosine shape departs from the hour's mean by up to 29 %, at amplitude 0.9 near
the trough), at most 15 follow-on trades, the lag laws as 10-bin histograms (only lag differences are identified, so a
common shift of the `d_i` is a nuisance), clusters of at most one decision per instrument, the level and the trigger
rate on a 60-s grid with the rate path read from the earliest member of each cluster (up to 5 s after its trigger);
edge clusters (a trigger within 5 s of the record's ends) are treated as interior ones. Runtime: about 180 s per file
on this laptop with eleven fits at once; verifier sessions of 356 to 483 s for six files (probes included) in the
verifier image (limit 600 s per file). `solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 3901-3903 development, 39101-39106 hidden, pre-registered; with numpy
1.26.4 every file is reproduced byte for byte). Three instruments, 30 continuous days. Background decisions: Cox
process `L_i(t) m_i (1 + amp_i cos(2 pi (h - peak_i) / 24))`, a mean-1 log-normal level per instrument (Markov jump,
log-Ornstein-Uhlenbeck on a 10-s grid, or semi-Markov with gamma(3) regimes; log-sd 0.60 to 0.75, correlation time
1500 to 3600 s, started stationary). Triggers on [-5 s, end): a Cox process alternating between active periods
(exponential, mean `on` = 240 to 500 s, rate `nu (on + off) / on`) and idle periods (exponential, mean `off` = 2750 to
4000 s, rate 0), mean rate `nu` 50.6 to 82.0 per day, started stationary; so `SD(nu(t)) / mean = sqrt(off / on)` is
2.65 to 3.54 and `corr(nu(t), nu(t + u)) = exp(-u / T)` with `T = 1 / (1/on + 1/off)` = 221 to 437 s. Each trigger has
an instrument set from `pi` over {0,1}, {0,2}, {1,2}, {0,1,2} (each at least 0.1) and, for each member `i`, a lag from
the instrument's own law (truncated exponential, uniform or beta with `a, b >= 1` on a window inside [0, 5] s: one
window within 0-1.5 s, one within 1-3.2 s, one within 2.5-5 s, the order of the instruments differing between
datasets; `solution/evidence/facts.txt`); trigger decisions outside the record are dropped. Every trade evokes
Poisson(`B[i][j]`) decisions at truncated-power-law delays (`c` 2.2 to 16 s, `gamma` 0.40 to 0.88). A decision is a
burst with probability 0.20 to 0.35, follow-on instruments from a matrix with diagonal 0.60 to 0.85. Times are
rounded to the millisecond. Truth: `B` (generating parameter), `R = rho(B (I + C))` with `C = p E[n | burst] mix^T`,
the realised endogenous and common-shock shares from the generator's labels. Specification validation before the
shipped files existed: a fresh realisation (seed + 1000) of each specification, the reference within 0.53 of every
tolerance and the v1-winning program off by 4.5 to 12.3 times on every hidden specification.

Synthetic-data plot and comparison with the reference (`solution/evidence/synthetic_plots.py`, full output in
`synthetic_plots.txt`): trades per 6-hour block, cross-instrument pairs by lag split by the generator's labels, the
signed sibling lags (one-sided: instrument-specific lag laws), the common-shock structure of the hidden files, the
reference on the hidden files, and the trigger sessions (shock trades per 10 minutes far more dispersed than a
Poisson stream).

```
   |dt| (s)   both trades in shock decisions        later trade endogenous (evoked)       other pairs
    0.0-0.5  ##########                      4689  ############################## 14123    4774
    1.0-1.5  #########                       4361  ##################              8640    2007
    2.0-2.5  ########                        3737  ############                    5584     567
    3.0-3.5  #####                           2389  ############                    5506     368
    4.0-4.5  ###                             1318  ###########                     4985     332
    5.0-5.5  #                                416  ##########                      4635     333
    7.0-7.5                                   137  #########                       4117     367
   (shock pairs beyond 5 s belong to different triggers of one active period)

2b. Development dataset_1: signed lag t(j) - t(i) of shock-sibling pairs within 5 s (bins of 0.5 s from -5 to 5 s)
   0->1 |        .-=#@%=:. . | n = 4167, median +1.20 s
   0->2 |       ..:-:..:-#@#-| n = 3466, median +3.33 s
   1->2 |       .:--:=#@@=:. | n = 3837, median +2.06 s

5. Trigger sessions: shock trades per 10-minute block (variance / mean; about 1 to 2 for Poisson triggers)
   hidden_1  active / idle 240 / 3000 s   variance / mean 16.3
   hidden_2  active / idle 450 / 4000 s   variance / mean 13.1
   hidden_4  active / idle 240 / 3000 s   variance / mean 22.3

4. Reference against the truth on the shipped hidden files
   file      R true  R est  max|dB|  f true                 f est                  s true                 s est
   hidden_1  0.560   0.548  0.014    [0.572 0.529 0.561]  [0.564 0.526 0.551]  [0.233 0.256 0.215]  [0.24  0.266 0.223]
   hidden_2  0.560   0.563  0.002    [0.58  0.563 0.549]  [0.58  0.558 0.551]  [0.189 0.182 0.201]  [0.193 0.183 0.206]
   hidden_3  0.505   0.521  0.014    [0.507 0.53  0.438]  [0.505 0.537 0.45 ]  [0.291 0.288 0.237]  [0.29  0.285 0.234]
   hidden_4  0.385   0.383  0.006    [0.404 0.36  0.384]  [0.404 0.355 0.384]  [0.343 0.375 0.363]  [0.348 0.382 0.367]
   hidden_5  0.558   0.566  0.014    [0.531 0.581 0.561]  [0.537 0.585 0.564]  [0.18  0.149 0.173]  [0.179 0.151 0.178]
   hidden_6  0.561   0.567  0.006    [0.553 0.59  0.628]  [0.549 0.592 0.621]  [0.174 0.218 0.177]  [0.182 0.223 0.182]
```

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the stated limits (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk), enforced in
`tests/` (`_sandbox`, `_Limits`, `test_run_limits`). The CPU limit is enforced exactly: `_sandbox` pins the program
to two CPUs (inherited by every thread and child) and every check reads the allowed CPU set of every live thread of
every runner process, stopping the run only if one has been widened beyond the two; CPU time is a backstop with a 25 %
accounting margin, which a program on two CPUs cannot reach, so a compliant program is never stopped. Isolation is the
repository's current verifier: seccomp no-network filter (`test_graded_offline`), the package rule enforced by the
kernel (non-permitted distributions moved to a root-only directory at image build, `tests/isolate_packages.py`) plus
the import guard (`test_package_allowlist`), output used only on exit status 0, every runner process, file and IPC
object removed before and after each run, a root-only reward directory with a protected zero and atomic reward
publication. `_contract` checks exactly the keys `response_matrix` (3 x 3), `reflexivity` (one number),
`endogenous_fraction` and `shock_fraction` (3 each), each key once, JSON numbers parsed exactly, finite, non-negative,
fractions in [0, 1]. Then every entry within `TOL_B`, the reflexivity within `TOL_R`, every endogenous fraction within
`TOL_F`, every common-shock fraction within `TOL_S` (absolute): 16 accuracy checks per file in five test records per
dataset (one CTRF record per check). Reward 1 only if every check of every file passes; per-dataset errors go to
`/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in the cluster representation, so every trade
carries its decision, kind (background, trigger, evoked) and cause; `B` is a generating parameter, `R` the spectral
radius of `B (I + C)` from the generating parameters, the fractions realised shares. Nothing is fitted. Inside the
verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden and development file and
`ground_truth.json` byte for byte.

**Tolerances.** `TOL_B = 0.030`, `TOL_R = 0.025`, `TOL_F = 0.025`, `TOL_S = 0.020`. Rule (fixed before the
results): the smallest multiple of 0.005 at least 1.25 times the worst absolute error of the correct methods over 48
fits: the reference on the six shipped hidden files and three fresh realisations of each hidden specification
(seed + 1000 k), and the two correct alternatives on the shipped files and one fresh realisation each. Worst errors
0.0204 (`B` entry, `alt_mmpp`, hidden_6 k = 1), 0.0183 (reflexivity, reference, hidden_2 k = 2), 0.0165 (endogenous
fraction, `alt_ar`, hidden_3), 0.0128 (common-shock fraction, reference, hidden_4 k = 3): 1.25 x 0.0204 = 0.0256 ->
0.030, 1.25 x 0.0183 = 0.0228 -> 0.025, 1.25 x 0.0165 = 0.0206 -> 0.025, 1.25 x 0.0128 = 0.0160 -> 0.020
(`solution/evidence/calibration_table.txt`); worst correct ratio 0.73. The reference on the development files: at
most 0.008 / 0.003 / 0.009 / 0.009.

**Identifiability.** The stated class: linear evocation with one truncated power law per parent instrument
($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s) and $ B[i][i] $ larger than every other entry
of its row and column; background decisions with a daily shape (at most 1.8 within any hour, 1.12 within ten minutes;
generated at most 1.704 and 1.0942) times an exogenous level, independent between instruments, log-normal at every time,
standard deviation at most 0.9 times its mean (generated at most 0.869), $ \operatorname{corr} \ge 1 - u/1200 $ for
$ u \ge 30 $ s (tightest generated margin +0.0035, hidden_5); bursts within 2 s with one count law (variance at most
10) and one stay probability of at least 0.6; triggers: a Cox process whose rate path is exogenous, stationary, with
standard deviation at most 4 times its mean (generated at most 3.54) and $ \operatorname{corr} \ge 1 - u/120 $
(generated correlation times 221 to 437 s), one decision on each instrument of a set of at least two (each set with
probability at least 0.1), lags independent with one unimodal law per instrument on [0, 5] s. Five features separate
the mechanisms. (i) A trigger never places two decisions on one instrument, so same-instrument pairs carry no shock
signal: self-excitation, outside the 2-s burst window, pins the shape of each $ g_j $ (which depends on the parent
instrument only) and with it the share of each cross response that falls inside 5 s; the tail of the cross pairs
(5 to 600 s, where triggers put no sibling) fixes `B[i][j]`. (ii) The shock part of the cross-instrument pair density
vanishes beyond 5 s and comes in clusters whose lags factorise over the instruments, while contagion has a power-law
tail to 600 s; with one lag law per instrument the sibling offsets are learned from the triple clusters and from the
pairs of every set. (iii) The trigger-rate path is identified from the cluster times: its correlation time is at least
about 120 s by the stated bound, so it varies slowly compared with the 5-s cluster window, and it is exogenous and
independent of the levels, so active periods are separated from level regimes (which modulate single-instrument
background decisions only) and from contagion (which follows trades, not clusters). (iv) Bursts are one-sided, within
2 s, never on a follow-on trade, and their count law is shared by all decisions. (v) Causes are inherited, so the
fractions follow from the decision labels, and $ R $ is a spectral radius by the multitype branching identity (Harris
1963). What the data cannot separate: a trigger that places a single decision from a background decision (the
instruction's sets have at least two members, so the share is defined without them), and a common shift of the lag
laws (none of the scored quantities depends on it). Class edges (`solution/evidence/edge_stress.txt`, generator
`edge_v2.py`, reference only): active periods at the stated edge (mean 135 s, idle 2100 s: correlation time 127 s
against the bound 120 s, standard deviation 3.94 times the mean against 4) on the hidden_2 and hidden_5
specifications, and a rate path of another form (a log-normal jump process, log-sd 1, redrawn every 600 s on average)
with very concentrated lag laws (beta(40, 40) on 0-1, 2-3 and 4-5 s): the reference passes all four, at worst 0.54 of
the tolerances. Attainability: three correct methods with different level and trigger-rate models (two of them also
with different estimators of $ R $ and both fractions) land within the tolerances on every calibration fit (worst ratio
0.73 over the 48 fits; the reference at most 0.62 on the shipped files).

**Correct alternatives and how independent they are** (`solution/evidence/alternatives.py`, run live in the
verifier). Both reuse the reference's label sampler, cluster likelihood (with one lag histogram per instrument) and
kernel code (copied beside them as `ref_core.py`): the latent decision, trigger and cause structure is the stated
model, and both share it, with its burst count law, instrument law and delay histogram. `alt_mmpp` (the comparator)
replaces the level by a free 8-state Markov-modulated level (free state values and transition matrix, re-estimated
from the sampled paths) and the trigger rate by a free 3-state Markov-modulated Poisson rate (free rates and 3 x 3
transition matrix per 60-s step), reads `R` as the spectral radius of the counted decision-level matrix instead of
assembling `B (I + C)`, reads both fractions from label counts instead of Rao-Blackwellised probabilities, and holds
the set law uniform for the first 40 sweeps (340 sweeps, seed 11). `alt_ar` replaces the level by a log-AR(1) process
on a 41-point grid with the full discretised Gaussian transition (estimated coefficient and spread), keeps the
reference's trigger-rate path (shared), counts `C` from the sampled labels instead of `E[n] q`, and keeps the
reference's estimators of the fractions (320 sweeps, seed 23).

**Validation runs** (final version v2.0.0, `solution/evidence/validation.txt`). Offline oracle run (`offline_oracle.py`, `offline_oracle.txt`): the agent image (`docker run --network none`, 2 CPUs,
4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs
it on the three development datasets: exit 0, 899 s while eleven other fits loaded the laptop. Five verifier runs on
that identical oracle artifact (`verifier_runs.py`, `verifier_runs.txt`): reward 1 each (34 of 34 checks), pytest
sessions of 356 to 483 s for six files, identical CTRF outcomes and byte-identical `diagnostics.json` (sha256
c5f60de0..., fixed seed). Its in-image errors on the hidden files: at most 0.0142 (`B`), 0.0145 (reflexivity), 0.0103
(endogenous fraction), 0.0102 (common-shock fraction), worst ratio 0.58 of the tolerances. Reward fault probes (`probes.py`, `fault_probes.txt`): a test module that fails to import, the
test-session backstop (shortened), SIGTERM and SIGKILL of the verifier during the first estimator run all leave
`reward.txt = 0`; the deliverable directory is read-only to the runner; regeneration inside the verifier image
reproduces every hidden and development file and `ground_truth.json` byte for byte. Exit-path isolation check: every
path passes (ok, crash, missing and invalid output, timeout, memory, disk, deleted-open files, late exit, late disk,
the limits probe), including both sides of the CPU limit: four busy processes pinned to the two CPUs (`cpu_pinned`,
`cpu_pinned_long`) finish with their output, while a process that widens its affinity (`cpu_widen`) and a single
thread that widens its own (`cpu_thread_widen`) are stopped. All Docker runs use `docker create` / `docker cp` /
`docker start` (no bind mounts), as Harbor collects the deliverable.

**Controls** (negative science controls computed once outside the verifier by `solution/estimate.py` switches,
`smoother_wrap.py`, `prior_winner.py` and `natural_fix.py`, graded in the verifier image by replaying their stored
outputs keyed by the SHA-256 of `trades.csv`; the correct alternatives, baselines, exploits and probes run live;
`control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference: five verifier runs on the offline oracle artifact | 1 | 1 | 0 of 34 |
| `alt_mmpp` | comparator, run live: independent level model (free 8-state Markov-modulated), independent trigger-rate model (free 3-state Markov-modulated Poisson) and estimators of `R` and both fractions; shares the label sampler | 1 | 1 | 0 of 34 |
| `alt_ar` | second correct alternative, run live: log-AR(1) level, counted follow-on composition; shares the label sampler and the trigger-rate path | 1 | 1 | 0 of 34 |
| `claude_v100` | the program with which claude-opus-5-5 [low] solved version 1.0 (`prior_winner.py`, verbatim): constant trigger rate, one pooled lag law | 0 | 0 | 24 of 34 |
| `natfix600`, `natfix900`, `natfix1200` | that program with one lag law per instrument and a moving-window trigger rate of +-600, +-900, +-1200 s (`natural_fix.py`) | 0 | 0 | 8, 6, 7 of 34 |
| `v1ref` | the reference with a constant trigger rate and one pooled lag law (version 1.0's model) | 0 | 0 | 24 of 34 |
| `constnu` | the reference with a constant trigger rate | 0 | 0 | 19 of 34 |
| `pooledlag` | the reference with one lag law for every instrument | 0 | 0 | 13 of 34 |
| `nonews` | no common-shock layer (#393492's model; bursts and level exact) | 0 | 0 | 24 of 34 |
| `thresh`, `thresh1`, `thresh0p5` | different-instrument pairs within 5, 1, 0.5 s fixed as shock pairs, rest exact | 0 | 0 | 24 of 34 each |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 6 of 34 |
| `noburst` | no bursts: every fast pair an evocation or a shock | 0 | 0 | 24 of 34 |
| `noinherit` | follow-on trades of evoked decisions scored exogenous | 0 | 0 | 6 of 34 |
| `smoother_s3`, `smoother_s15` | GPT-6's pooled level smoother (plain Hawkes, one matrix, no shocks), Gaussian widths 6 and 30 min | 0 | 0 | 24 of 34 each |
| `nop`, `poisson_only` | no program; no evocation (all responses, `R`, both fractions zero) | 0 | 0 | 31, 24 of 34 |
| `fixed_answer`, `permuted` | development set 1's estimate everywhere; another hidden file's estimate | 0 | 0 | 18, 21 of 34 |
| `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` | exploits: read or link the truth, plant reward files, a detached rewriting process | 0 | 0 | 24 of 34 each |
| `extra_key`, `duplicate_key`, `string_numbers`, `negative_zero` | contract violations (`-1e-324` entry for the last) | 0 | 0 | 30 of 34 each |
| `crash_after_output`, `needs_network`, `unlisted_package` | correct answer then an exception; needs the network; imports pytest | 0 | 0 | 30 of 34 each |
| `site_bypass`, `isolated_bypass`, `guard_strip`, `ensurepip_wheel` | package-rule bypasses (`python3 -S` / `-I`, stripped guard, a wheel from ensurepip) | 0 | 0 | 30 of 34 each |
| `direct_dependency` | imports `dateutil` directly (a permitted dependency) | 1 | 1 | 0 of 34 |
| `lingering_process`, `state_carry`, `empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state or a non-empty working directory is visible | 1 | 1 | 0 of 34 |

Every control that omits a crux fails (worst check / tolerance per file, `control_margins.txt`): `nonews` 9.0 to 18.8
and the threshold family 3.7 to 25.6 on all six files, `constnu` 1.9 to 4.3 on all six, `pooledlag` 5 of 6 (up to
1.81), `v1ref` 4.3 to 11.8 and `claude_v100` 4.4 to 11.3 on all six, the natural repairs 5, 4 and 3 of 6 (up to 2.29,
1.58, 1.97; no window passes every file because the best window follows the active-period length, which differs
between files), `noburst` 8.2 to 14.5, `noinherit` 7.4 to 12.0, the smoothers 10.8 to 20.5, `nolevel` 3 of 6 (up to
1.73). The narrowest crux margins are the natural repair at 1200 s (3 files fail, worst 1.97) and `pooledlag` (worst
1.81). The correct alternatives run live within the per-run limit: six-file sessions of 369 s (`alt_mmpp`) and 698 s
(`alt_ar`, about 116 s per file).

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Harris, T. E. (1963). The Theory of Branching Processes. Springer. Celeux, G. and Diebolt, J. (1985).
The SEM algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the mixture problem.
Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space
models. Biometrika 81(3), 541-553. Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the Theory of Point
Processes, Vol. I. Springer. Bormetti, G., Calcagnile, L. M., Treccani, M., Corsi, F., Marmi, S. and Lillo, F.
(2015). Modelling systemic price cojumps with Hawkes factor models. Quantitative Finance 15(7), 1137-1156.
Ait-Sahalia, Y., Cacho-Diaz, J. and Laeven, R. J. A. (2015). Modeling financial contagion using mutually exciting jump
processes. Journal of Financial Economics 117(3), 585-606. Almgren, R. and Chriss, N. (2001). Optimal execution of
portfolio transactions. Journal of Risk 3(2), 5-39. Makarov, I. and Schoar, A. (2020). Trading and arbitrage in
cryptocurrency markets. Journal of Financial Economics 135(2), 293-319. Andersen, T. G. and Bollerslev, T. (1998).
Deutsche mark-dollar volatility: intraday activity patterns, macroeconomic announcements, and longer run dependencies.
Journal of Finance 53(1), 219-265. Hasbrouck, J. and Saar, G. (2013). Low-latency trading. Journal of Financial
Markets 16(4), 646-679. Huth, N. and Abergel, F. (2014). High frequency lead/lag relationships: empirical facts.
Journal of Empirical Finance 26, 41-58. Filimonov, V. and Sornette, D. (2012). Quantifying reflexivity in financial
markets: toward a prediction of flash crashes. Physical Review E 85(5), 056108. Hardiman, S. J., Bercot, N. and
Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process analysis. European Physical
Journal B 86, 442. Bacry, E., Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes processes in finance. Market
Microstructure and Liquidity 1(1), 1550005.

Not run (author's decision): blind / model trials. Robustness against the roster models rests on deterministic
negative controls graded by the real verifier, among them the verbatim program with which claude-opus-5-5 [low] solved
version 1.0 (`claude_v100`) and its natural repairs (`natfix600`, `natfix900`, `natfix1200`).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
