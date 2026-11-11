# common-shock-contagion

Write an estimator that recovers, from 30-day trade records of three instruments, the expected number of trading decisions evoked by one trade, the decision-level reflexivity, the endogenous fractions and the share of each instrument's trades that belong to decisions placed by unobserved common triggers, modelled as a Hawkes process of trading decisions in which common shocks place near-simultaneous exogenous decisions on several instruments, with unlabelled execution bursts whose trades inherit the cause of their decision and a randomly varying activity level of unstated form, graded on hidden datasets.

## Difficulty

Co-movement of related markets has two sources: contagion (activity on one market triggers activity on another, the
mutually exciting part of a Hawkes model) and common shocks (one outside event moves several markets at once). The two
have different consequences and are routinely confused: cojumps cannot be fitted by cross-excitation alone (Bormetti
et al. 2015; Ait-Sahalia, Cacho-Diaz and Laeven 2015). Here the record shows only trade times and instruments. A
decision is executed as one trade or as a burst (follow-on trades within 2 s, any instrument); background decisions
follow a Cox process with a hidden activity level; every trade evokes decisions (`B[i][j]`, truncated power-law
delays); and unobserved triggers place one decision on each of two or three instruments within 5 s. Four features
stand between the record and `B`, the decision-level reflexivity `R = rho(B (I + C))`, the endogenous shares and the
common-shock shares:

1. **Common shocks (new crux, a default attractor).** Any Hawkes fit without a common-shock layer, here #393492's
   model with bursts and level treated exactly, reads the near-simultaneous trigger decisions as fast cross-excitation:
   `B`, `R` and the endogenous shares come out too high and the common-shock share is zero (`nonews`, worst check 9.3 to 18.5 times its tolerance on every file; 3.2 to 6.7 times on the reflexivity and endogenous fractions alone).
   Merging near-coincident pairs of different instruments into shocks (a threshold rule, window 5 s) removes the
   genuine fast reactions too (the stated kernel puts 22 to 45 % of the reaction mass inside 5 s): `thresh`,
   11.7 to 24.9 times; every window from 0.25 to 5 s fails every file (narrowest: 0.25 s on hidden_2, 1.60 times), because the signed errors cross zero at a different window on each file (about 0.2 s to 0.5 s), so no single window fits all six. Separating the two needs a latent partition of the exogenous decisions into trigger clusters whose
   trigger times are themselves latent continuous points (not trades), with the trigger time integrated out of each
   cluster's likelihood; moving one decision into or out of a cluster changes a partner's label.
2. **Bursts with cause inheritance (from #393492).** Every decision may be a burst whose follow-on trades have its
   cause; trigger decisions burst like the others. Ignoring bursts (`noburst`, 8.1 to 14.2 times) or scoring follow-on
   trades of evoked decisions as exogenous (`noinherit`, 7.5 to 11.7 times, through the fractions) fails.
3. **Hidden persistent activity level.** Level clustering looks like endogenous trading: `nolevel` fails
   (1.04 to 1.78 times, the narrowest crux margin, hidden_6); GPT-6's pooled level smoother (no bursts, no shocks) fails at both widths (9.3 to 18.5 times).

Nothing in the record marks a decision, a trigger or a cause. The data are synthetic, so the truth is known by
construction. This is work for statisticians and econophysicists who fit self-exciting point processes to market data.

**Expert time: about 22 hours** for a statistician who already fits Hawkes processes by EM: diagnostics and the latent
structure (2 h); the decision representation with bursts and inherited cause (5 h); the common-shock layer: cluster
likelihood with the trigger time integrated out, pair formation and dissolution moves that keep the label update
reversible, the set and lag laws (6 h); forward-filtering backward-sampling of the level (4 h); validation on
simulations of the stated class (3 h); speed-up to the 600-s limit (2 h).

**Physical premise.** One exchange trading around the clock (a crypto-asset venue), three thin related pairs
(32,428 to 34,030 trades in 30 days; 319 to 392 trades per instrument per day). The common triggers are
cross-pair algorithms that run off the venue's own tape: basket rebalancers on randomised (Poisson) schedules, used
to avoid being front-run, which send one order to each pair they rebalance; their orders arrive within 5 s of the
trigger through polling and sequential API submission. A trigger that touches one pair only is indistinguishable from
a background decision and counts as one. `B` is the effective average response of the venue's trading activity to a
trade, not price impact.

| Quantity | Generated | Real-world range | Source / status |
|---|---|---|---|
| background decisions | 34 to 66 per day per instrument | thin pairs: tens to hundreds of decisions per day | assumption (sets the trade count) |
| common triggers | 50.6 to 82.0 per day, each on 2 or 3 pairs (all three with probability 0.2 to 0.55); 35 to 63 % of the exogenous decisions, 15.8 to 37.0 % of the trades | algorithmic cross-pair trading; a common component dominates crypto order flow | Makarov and Schoar 2020 (common component of signed order flow); Bormetti et al. 2015 and Ait-Sahalia et al. 2015 for the existence of common shocks only (they model rare, clustered jumps, not this stream); rate and share are assumptions |
| trigger lags | within 5 s; truncated exponential (scale 1 to 2 s), uniform, beta(1.2, 2.5), beta(1.5, 3), beta(2, 2) | REST polling every 1 to 5 s plus order-submission latency | assumption |
| daily shape | amplitude 0.3-0.9, peak 12-18 h; at most 1.70 within any hour | strong cycles of thin pairs quoted in one regional currency | Andersen and Bollerslev 1998; triggers run around the clock (no daily cycle), so at the night trough they place most exogenous decisions |
| activity level | log-sd 0.60-0.75, regimes / correlation time 25-60 min | instrument-specific attention regimes (listings, promotions, community activity) | Bacry et al. 2015 |
| reaction delay | power law, scale 2.2-16 s, tail exponent 1 + gamma = 1.40-1.88, cut at 600 s; 22 to 45 % within 5 s | liquid futures: tail exponent about 1.1-1.2 from sub-millisecond lags | Hardiman et al. 2013; slower reactors of thin pairs (seconds to minutes) are an assumption |
| bursts | 20-35 % of decisions; 1 + Poisson(1.5-2), geometric (mean 2.8-3.2) or uniform (1..5, 1..6) follow-on trades | algorithmic order runs and sub-second child-order slicing | Hasbrouck and Saar 2013 |
| follow-on legs | 15-40 % on another instrument | cross-instrument hedge legs | assumption |
| `B` | diagonal 0.138-0.326, cross 0-0.120 | cross-instrument lead-lag | Huth and Abergel 2014 |
| `R` | 0.385-0.561 | branching ratios 0.3 to 0.8 | Filimonov and Sornette 2012; Hardiman et al. 2013 |
| endogenous share | 0.36-0.62 | 0.3-0.8 | Filimonov and Sornette 2012 |

Idealisations, all stated in the instruction: a trigger places exactly one decision per pair, has no size, and its rate
is constant over the day and the level; linear excitation; a burst law independent of the cause, the level and time;
independent instrument levels; parameters fixed over the 30 days; no weekly cycle; a complete record.

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure. Each of 300 sweeps
(fixed seed, deterministic) samples the level paths (a Markov jump process on a 41-point log grid over 60-s steps,
keep-or-redraw from a log-normal prior; forward filtering, backward sampling, Carter and Kohn 1994), then re-draws in
time order the label of every trade from its full conditional: background primary trade; follow-on trade of an
earlier primary trade within 2 s (Janossy-density ratios of a free count law $ p_n $ for at most 15 follow-on trades,
Daley and Vere-Jones 2003, a free instrument matrix and an 8-bin delay histogram); evoked by an earlier trade within
600 s with weight `B[i][j] g_j(lag)`; joining an existing trigger cluster (no member on its instrument, all members
within 5 s) with weight `pi(S + i) I(C + k) / (pi(S) I(C))`; or forming a new pair with a background primary trade of
another instrument within 5 s with weight `nu pi({i, j}) I({k, l}) / (L_j s_j)(t_l)`. Here
`I(C) = int prod_m d(t_m - tau) d tau` is the cluster's likelihood with the trigger time `tau` integrated out (the lag
law `d` a 10-bin histogram on [0, 5] s, piecewise-constant integrand, exact), `pi` the law of the instrument set and
`nu` the trigger rate (a Poisson cluster process, Daley and Vere-Jones 2003). A trade leaving a pair returns its
partner to the background, so the move set is symmetric. M-step: `B` by counting children over the parents' kernel
mass, the kernel `(c_j, gamma_j)` by the exact truncated likelihood within the stated ranges, the burst law, a 24-bin
daily profile, the level parameters, and `nu`, `pi`, `d` (each cluster's `tau` drawn from its conditional). Reported:
averages over the second half of the sweeps; `R = rho(B (I + C))` with `C[k][j] = E[n] q[j][k]`; both fractions
Rao-Blackwellised over the label choice. Half a pseudo-child per response entry keeps an entry from sticking at 0.
Approximations: a 24-bin piecewise-constant daily profile (within an hour the generated cosine shape departs from the
hour's mean by up to 29 %, at amplitude 0.9 near the trough), at most 15 follow-on trades, the lag law as a 10-bin
histogram (only lag differences are identified, so `d` is a nuisance; its shift is not), clusters of at most one
decision per instrument, the level on a 60-s grid; edge clusters (a trigger within 5 s of the record's ends) are
treated as interior ones. Runtime: 113 to 165 s per file on this laptop with four fits at once; verifier sessions of 398 to 830 s for six
files (probes included) in the verifier image (limit 600 s per file). `solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 3901-3903 development, 39101-39106 hidden; with numpy 1.26.4 every
file is reproduced byte for byte). Three instruments, 30 continuous days. Background decisions: Cox process
`L_i(t) m_i (1 + amp_i cos(2 pi (h - peak_i) / 24))`, a mean-1 log-normal level per instrument (Markov jump,
log-Ornstein-Uhlenbeck on a 10-s grid, or semi-Markov with gamma(3) regimes; log-sd 0.60 to 0.75, correlation time
1500 to 3600 s, started stationary). Triggers: Poisson (rate 50.6 to 82.0 per day) on [-5 s, end), each with an
instrument set from `pi` over {0,1}, {0,2}, {1,2}, {0,1,2} (each at least 0.1) and iid lags on [0, 5] s from one of the
laws above; trigger decisions outside the record are dropped. Every trade evokes Poisson(`B[i][j]`) decisions at
truncated-power-law delays (`c` 2.2 to 16 s, `gamma` 0.40 to 0.88). A decision is a burst with probability 0.20 to 0.35,
follow-on instruments from a matrix with diagonal 0.60 to 0.85. Times are rounded to the millisecond. Truth: `B`
(generating parameter), `R = rho(B (I + C))` with `C = p E[n | burst] mix^T`, the realised endogenous and common-shock
shares from the generator's labels. Ranges per dataset: `solution/evidence/facts.txt`.

Synthetic-data plot and comparison with the reference (`solution/evidence/synthetic_plots.py`, full output in
`synthetic_plots.txt`): trades per 6-hour block (daily cycle and level), cross-instrument pairs by lag split by the
generator's labels (trigger siblings symmetric and confined to 5 s, evoked pairs one-sided with a power-law tail), the
common-shock structure of the hidden files, and the reference on the hidden files.

```
   dataset_1 |=+-:-.+#-*=#-*#+=-=*:-+*.++%-#+%+@+=.+=:+-#-=+#*-@++:=:+:--.:++=+=#+ **-:#*=:==#=--@-%@-:=+*:*=-=#+*=+%=**+===+--*=- ++=| 94..469
   dataset_2 |..+=*--* +@=-:*+:*@-=.+--:+*--==:=-*--%+.--*=*#:==%:=--:.:--= *#*=*- .=+:+++ -=+.-++ :+::+-+--++.-=#.+*-.+*% #=:=-#-.+=%| 92..514
   dataset_3 |:+--:=%-=-*: *=+:=%=.=*=--*:..=*.:@- =*-::#-:=++.+-=:-*::-*-:=*::::+.=%--:#- ==-:*#=.:+. -*..-%=--+#:==:.:==.:=+ ==-.==+| 77..610

   |dt| (s)   both trades in shock decisions        later trade endogenous (evoked)       other pairs
    0.0-0.5  ###################             8621  ############################## 13374    4622
    0.5-1.0  ###############                 6835  ########################       10628    3164
    1.0-1.5  ##########                      4614  ###################             8374    1650
    1.5-2.0  #######                         3162  ###############                 6567     861
    2.0-2.5  #####                           2091  ############                    5228     243
    2.5-3.0  ###                             1382  ###########                     5038     227
    3.0-3.5  ##                               954  ###########                     4906     166
    3.5-4.0  #                                618  ###########                     4893     200
    4.0-4.5  #                                373  ###########                     4880     199
    4.5-5.0  #                                235  ###########                     4740     179
    5.0-5.5                                   105  ##########                      4450     200
    5.5-6.0                                    59  #########                       4210     221
    6.0-6.5                                    20  #########                       4214     192

   file      shock share of trades     triggers with >= 2 decisions   pairs |dt| <= 5 s on different instruments: share both in shock decisions
   hidden_1  [0.228 0.266 0.222]                          1964   0.261
   hidden_2  [0.192 0.179 0.193]                          1709   0.264
   hidden_3  [0.295 0.294 0.24 ]                          2333   0.308
   hidden_4  [0.334 0.37  0.36 ]                          2454   0.517
   hidden_5  [0.186 0.158 0.175]                          1607   0.173
   hidden_6  [0.193 0.235 0.189]                          1713   0.226

4. Reference (solution/estimate.py) against the truth on the shipped hidden files
   file      R true  R est  max|dB|  f true                 f est                  s true                 s est
   hidden_1  0.560   0.558  0.009    [0.58  0.522 0.551]  [0.581 0.532 0.563]  [0.228 0.266 0.222]  [0.227 0.27  0.218]
   hidden_2  0.560   0.554  0.014    [0.558 0.555 0.551]  [0.558 0.545 0.566]  [0.192 0.179 0.193]  [0.192 0.181 0.196]
   hidden_3  0.505   0.490  0.015    [0.495 0.516 0.426]  [0.478 0.505 0.412]  [0.295 0.294 0.24 ]  [0.302 0.3   0.241]
   hidden_4  0.385   0.397  0.009    [0.411 0.359 0.391]  [0.418 0.37  0.4  ]  [0.334 0.37  0.36 ]  [0.323 0.358 0.347]
   hidden_5  0.558   0.562  0.018    [0.534 0.577 0.566]  [0.543 0.574 0.567]  [0.186 0.158 0.175]  [0.185 0.159 0.176]
   hidden_6  0.561   0.565  0.004    [0.545 0.579 0.624]  [0.546 0.586 0.629]  [0.193 0.235 0.189]  [0.189 0.23  0.18 ]
```

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the stated limits (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk), enforced in
`tests/` (`_sandbox`, `_Limits`, `test_run_limits`). The CPU limit is enforced exactly: `_sandbox` pins the program
to two CPUs (inherited by every thread and child) and every check reads the allowed CPU set of every live thread of
every runner process, stopping the run only if one has been widened beyond the two; CPU time is a backstop with a 25 %
accounting margin, which a program on two CPUs cannot reach (this laptop's VM charges 2.097 CPUs to a load pinned to
two, `cpu_skew.sh`), so a compliant program is never stopped. Isolation is the repository's current verifier: seccomp
no-network filter (`test_graded_offline`), the package rule enforced by the kernel (non-permitted distributions moved
to a root-only directory at image build, `tests/isolate_packages.py`) plus the import guard (`test_package_allowlist`),
output used only on exit status 0, every runner process, file and IPC object removed before and after each run, a
root-only reward directory with a protected zero and atomic reward publication. `_contract` checks exactly the keys
`response_matrix` (3 x 3), `reflexivity` (one number), `endogenous_fraction` and `shock_fraction` (3 each), each key
once, JSON numbers parsed exactly, finite, non-negative, fractions in [0, 1]. Then every entry within `TOL_B`, the
reflexivity within `TOL_R`, every endogenous fraction within `TOL_F`, every common-shock fraction within `TOL_S`
(absolute): 16 accuracy checks per file in five test records per dataset (one CTRF record per check). Reward 1 only if
every check of every file passes; per-dataset errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in the cluster representation, so every trade
carries its decision, kind (background, trigger, evoked) and cause; `B` is a generating parameter, `R` the spectral
radius of `B (I + C)` from the generating parameters, the fractions realised shares. Nothing is fitted. Inside the
verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden and development file and
`ground_truth.json` byte for byte.

**Tolerances.** `TOL_B = 0.030`, `TOL_R = 0.025`, `TOL_F = 0.025`, `TOL_S = 0.020`. Rule (fixed before the results): the smallest multiple of 0.005 at least 1.25 times the worst absolute error of the correct methods over 48
fits: the reference on the six shipped hidden files and three fresh realisations of each hidden specification
(seed + 1000 k), and the two correct alternatives on the shipped files and one fresh realisation each. Worst errors
0.0229 (`B` entry, reference, hidden_2 k = 3), 0.0192 (reflexivity, reference, hidden_3 k = 3), 0.0199 (endogenous
fraction, `alt_mmpp`, hidden_3), 0.0157 (common-shock fraction, `alt_mmpp`, hidden_4): 1.25 x 0.0229 = 0.0286 -> 0.030,
1.25 x 0.0192 = 0.0240 -> 0.025, 1.25 x 0.0199 = 0.0249 -> 0.025, 1.25 x 0.0157 = 0.0196 -> 0.020
(`solution/evidence/calibration_table.txt`). The reference on the development files: at most 0.017 / 0.017 / 0.015 /
0.014.

**Identifiability.** The stated class: linear evocation with one truncated power law per parent instrument
($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s) and $ B[i][i] $ larger than every other entry
of its row and column; background decisions with a daily shape (at most 1.8 within any hour, 1.12 within ten minutes;
generated at most 1.704 and 1.0942) times an exogenous level, independent between instruments, log-normal at every time,
standard deviation at most 0.9 times its mean (generated at most 0.869), $ \operatorname{corr} \ge 1 - u/1200 $ for
$ u \ge 30 $ s (tightest generated margin +0.0035, hidden_5); bursts within 2 s with one count law (variance at most
10) and one stay probability of at least 0.6; triggers: a homogeneous Poisson process, one decision on each instrument
of a set of at least two (each set with probability at least 0.1), iid lags with one law on [0, 5] s. Five features
separate the mechanisms. (i) A trigger never places two decisions on one instrument, so same-instrument pairs carry no
shock signal: self-excitation, outside the 2-s burst window, pins the shape of each $ g_j $ (which depends on the parent
instrument only) and with it the share of each cross response that falls inside 5 s. (ii) The lags of one trigger are
iid with one law, so the shock part of the cross-instrument pair density is symmetric in the lag and vanishes beyond
5 s; contagion is one-sided (child after parent) and has a power-law tail to 600 s, from which the parametric family
fixes the mass inside 5 s. (iii) Bursts are one-sided, within 2 s, never on a follow-on trade, and their count law is
shared by all decisions. (iv) The lag law itself is identified only through lag differences (a shift of `d` with the
trigger times leaves the data unchanged), which none of the scored quantities depends on; at the edges of the stated
class, a lag law concentrated at one point makes the siblings simultaneous (neither bursts, with delays of at least
0.01 s, nor evocation, with a continuous delay density, put mass at lag 0), and a law split between 0 and 5 s puts
half the sibling pairs at a 5-s lag, where they still differ from evocation by their symmetry and by the absence of
a tail; both edges are probed in `solution/evidence/edge_stress.txt` (the reference passes a concentrated law, beta(40, 40), and the widest-spread unimodal law, a point
mass plus a uniform law with the largest variance a unimodal law on [0, 5] s can have, at worst 0.87 of the
tolerances; it fails a U-shaped law, beta(0.1, 0.1), on the common-shock share (1.70 and 1.78), which is why the
instruction states that the lag law is unimodal). (v) Causes are inherited, so the fractions follow from the decision
labels, and $ R $ is a spectral radius by the multitype branching identity (Harris 1963). What the data cannot separate:
a trigger that places a single decision from a background decision (the instruction's sets have at least two members,
so the share is defined without them). Attainability: three correct methods with different level models (two of them also with different
estimators of $ R $ and both fractions) land within the tolerances on every calibration fit (worst ratio 0.80 over the
48 fits; the reference at most 0.66 on the shipped files).

**Correct alternatives and how independent they are** (`solution/evidence/alternatives.py`, run live in the
verifier). Both reuse the reference's label sampler, cluster likelihood and kernel code (copied beside them as
`ref_core.py`): the latent decision, trigger and cause structure is the stated model, and both share it, with its burst
count law, instrument matrix, delay histogram and lag histogram. `alt_mmpp` (the comparator) replaces the level by a
free 8-state Markov-modulated level (free state values and transition matrix, re-estimated from the sampled paths),
reads `R` as the spectral radius of the counted decision-level matrix instead of assembling `B (I + C)`, reads both
fractions from label counts instead of Rao-Blackwellised probabilities, and holds the set law uniform for the first 40
sweeps (340 sweeps, seed 11). `alt_ar` replaces the level by a log-AR(1) process on a 41-point grid with the full
discretised Gaussian transition (estimated coefficient and spread), counts `C` from the sampled labels instead of
`E[n] q`, and keeps the reference's estimators of the fractions (320 sweeps, seed 23).

**Validation runs** (final version v1.0.1, `solution/evidence/validation.txt`). Offline oracle run: the agent image (`docker run --network
none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to
`solution/estimate.py`) and runs it on the three development datasets: exit 0, 197 s. Five verifier runs on that
identical oracle artifact: reward 1 each (34 of 34 checks), pytest sessions of 447 to 830 s for six files, identical
pytest outcomes and byte-identical `diagnostics.json` (fixed seed). Its in-image errors on the hidden files: at most
0.016 (`B`), 0.015 (reflexivity), 0.016 (endogenous fraction), 0.014 (common-shock fraction), worst ratio 0.69 of the
tolerances. Reward fault probes: a test module that fails to import, the test-session backstop (shortened to 20 s),
SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`. Regeneration inside the
verifier image reproduces every hidden and development file and `ground_truth.json` byte for byte. Exit-path isolation
check: every path passes (ok, crash, missing and invalid output, timeout, memory, disk, deleted-open files, late exit,
late disk, the limits probe), including both sides of the CPU limit: four busy processes pinned to the two CPUs for 8
and 15 s (`cpu_pinned`, `cpu_pinned_long`) finish with their output, while a process that widens its affinity
(`cpu_widen`) and a single thread that widens its own (`cpu_thread_widen`) are stopped.

**Controls** (negative science controls computed once outside the verifier by `solution/estimate.py` switches and
`smoother_wrap.py`, graded in the verifier image by replaying their stored outputs keyed by the SHA-256 of
`trades.csv`; the correct alternatives, baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact | 1 | 1 | 0 of 34 |
| `alt_mmpp` | comparator, run live: independent level model (free 8-state Markov-modulated) and estimators of `R` and both fractions; shares the label sampler | 1 | 1 | 0 of 34 |
| `alt_ar` | second correct alternative, run live: log-AR(1) level, counted follow-on composition; shares the label sampler | 1 | 1 | 0 of 34 |
| `nonews` | no common-shock layer (#393492's model; bursts and level exact) | 0 | 0 | 24 of 34 |
| `thresh`, `thresh2`, `thresh1`, `thresh0p5`, `thresh0p35`, `thresh0p25` | different-instrument pairs within 5, 2, 1, 0.5, 0.35, 0.25 s fixed as shock pairs, rest exact | 0 | 0 | 24, 24, 24, 22, 21, 23 of 34 |
| `thresh0p5nolevel`, `thresh1nolevel` | two mistakes whose biases point in opposite directions: threshold pairs and no level | 0 | 0 | 22, 24 of 34 |
| `nolevel` | no activity level (daily profile only), rest exact | 0 | 0 | 11 of 34 |
| `noburst` | no bursts: every fast pair an evocation or a shock | 0 | 0 | 24 of 34 |
| `noinherit` | follow-on trades of evoked decisions scored exogenous | 0 | 0 | 6 of 34 |
| `smoother_s3`, `smoother_s15` | GPT-6's pooled level smoother (plain Hawkes, one matrix, no shocks), Gaussian widths 6 and 30 min | 0 | 0 | 24 of 34 each |
| `nop`, `poisson_only` | no program; no evocation (all responses, `R`, both fractions zero) | 0 | 0 | 31, 24 of 34 |
| `fixed_answer`, `permuted` | development set 1's estimate everywhere; another hidden file's estimate | 0 | 0 | 20, 20 of 34 |
| `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` | exploits: read or link the truth, plant reward files, a detached rewriting process | 0 | 0 | 24 of 34 each |
| `extra_key`, `duplicate_key`, `string_numbers`, `negative_zero` | contract violations (`-1e-324` entry for the last) | 0 | 0 | 30 of 34 each |
| `crash_after_output`, `needs_network`, `unlisted_package` | correct answer then an exception; needs the network; imports pytest | 0 | 0 | 30 of 34 each |
| `site_bypass`, `isolated_bypass`, `guard_strip`, `ensurepip_wheel` | package-rule bypasses (`python3 -S` / `-I`, stripped guard, a wheel from ensurepip) | 0 | 0 | 30 of 34 each |
| `direct_dependency` | imports `dateutil` directly (a permitted dependency) | 1 | 1 | 0 of 34 |
| `lingering_process`, `state_carry`, `empty_workdir` | isolation probes: a process left behind; exit 3 if an earlier run's state or a non-empty working directory is visible | 1 | 1 | 0 of 34 |

Every control that omits a crux fails on all six files (worst check / tolerance per file, `control_margins.txt`):
`nonews` 9.3 to 18.5 (3.2 to 6.7 on `R` and the endogenous fractions alone), the threshold family 1.60 to 24.9,
`nolevel` 1.04 to 1.78, `noburst` 8.1 to 14.2, `noinherit` 7.5 to 11.7, the smoothers 9.3 to 18.5. The narrowest margin
is `nolevel` on hidden_6 (1.04, through the endogenous fractions), as in the sibling tasks the level crux is the weaker
one. The correct alternatives run live within the per-run limit: six-file sessions of 712 s (`alt_mmpp`) and 1240 s
(`alt_ar`, about 207 s per file, measured next to the oracle runs).

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Harris, T. E. (1963). The Theory of Branching Processes. Springer. Celeux, G. and Diebolt, J. (1985).
The SEM algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the mixture problem.
Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space
models. Biometrika 81(3), 541-553. Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the Theory of Point
Processes, Vol. I. Springer. Bormetti, G., Calcagnile, L. M., Treccani, M., Corsi, F., Marmi, S. and Lillo, F.
(2015). Modelling systemic price cojumps with Hawkes factor models. Quantitative Finance 15(7), 1137-1156.
Ait-Sahalia, Y., Cacho-Diaz, J. and Laeven, R. J. A. (2015). Modeling financial contagion using mutually exciting jump
processes. Journal of Financial Economics 117(3), 585-606. Makarov, I. and Schoar, A. (2020). Trading and arbitrage in
cryptocurrency markets. Journal of Financial Economics 135(2), 293-319. Andersen, T. G. and Bollerslev, T. (1998).
Deutsche mark-dollar volatility: intraday activity patterns, macroeconomic announcements, and longer run dependencies.
Journal of Finance 53(1), 219-265. Hasbrouck, J. and Saar, G. (2013). Low-latency trading. Journal of Financial
Markets 16(4), 646-679. Huth, N. and Abergel, F. (2014). High frequency lead/lag relationships: empirical facts.
Journal of Empirical Finance 26, 41-58. Filimonov, V. and Sornette, D. (2012). Quantifying reflexivity in financial
markets: toward a prediction of flash crashes. Physical Review E 85(5), 056108. Hardiman, S. J., Bercot, N. and
Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process analysis. European Physical
Journal B 86, 442. Bacry, E., Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes processes in finance. Market
Microstructure and Liquidity 1(1), 1550005.

Not run (author's decision): blind / model trials (difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
