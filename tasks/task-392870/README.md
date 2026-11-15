# news-spike-reflexivity

Write an estimator that recovers, from 30-day trade records of three trading pairs of one token, the trade-level
branching matrix of reflexive trading `A = (I + M) B` and its spectral radius, the endogenous share of each pair's
trades, and the share of each pair's trades that belongs to decisions driven by unrecorded news. Execution bursts
that inherit their decision's cause, stronger reactions in the 600 s after each news event, and a randomly varying
base activity level (a common factor times a pair factor, forms unstated) are part of the record; graded on hidden
datasets.

## Difficulty

How much trading reacts to earlier trading (reflexivity) is read off a mutually exciting (Hawkes) model of trade
times: the spectral radius of its branching matrix is the reflexivity index and the endogenous share follows from it
(Filimonov and Sornette 2012; Hardiman, Bercot and Bouchaud 2013). Whether that reading is right is the endo-exo
problem: exogenous shocks that are not modelled are read as self-excitation, and the estimates drift towards
criticality (Filimonov and Sornette 2015; Wheatley, Wehrli and Sornette 2019). Here the shocks are news events at
unrecorded times. Each one starts a burst of exogenous decisions on all three pairs that lasts minutes (median delay
31 to 104 s by dataset), the time scale of a reflexive cascade, so on the tape a news burst and its reactions read as
one cascade (synthetic plots, section 2).

1. **News spikes that mimic cascades (new crux; default attractor that the agent's own checks cannot see).** A
   burst-aware Hawkes fit with a slow activity level and no news layer (`nonews`: bursts with cause inheritance and
   the stated common-factor level, exact; only the news layer is missing) reads 15 to 28 % of the trades as
   reactions. It overstates the spectral radius by +0.24 to +0.41 and the endogenous shares by +0.19 to +0.31, and
   fails every hidden file by 3.0 to 4.4 times a bound. A fast free level, the obvious repair (`fastlevel`: no persistence cap, refresh probability up to 0.5 per
   minute), does not help: a level with one law stays slow because most of the record is calm, and it fails by the
   same margins. Thresholding the spikes (`detect`: trades in 20-s bins far above a rolling median are news, the rest
   fitted exactly) misses the small events and the tails of the large ones. Its news fractions are off by up to
   0.22, and it fails every file, by 1.06 to 2.4 times. Separating news from reflexivity needs the
   latent structure: news events with unrecorded onsets shared by the three pairs, a random size per event, one
   response profile of unstated form, and members tied to the onset rather than to earlier trades. Only then can the
   stated kernel family carry the evocation mass from its short-lag head (a scale of at least 2 s puts 10 to 27 % of it within
   2 s), while the profile cap (at most a third of a response within 10 s) keeps news off that head.
2. **Execution bursts with cause inheritance (from #393492).** One decision is executed as several trades within 2 s;
   legs of a news-driven decision are news-driven, legs of an evoked one are endogenous children of its parent.
   Ignoring bursts (`noburst`) fails by 3.9 to 6.2 times and scoring legs as base flow (`noinherit`) by 2.2 to 3.5
   times. GPT-6's pooled level smoother (from #392739; no bursts, no news) fails by 4.8 to 7.0 times at both widths.
3. **Common-factor activity level (weaker crux).** The base rate is `C D_i` times a daily shape. Leaving the level
   out (`nolevel`, everything else exact) fails 5 of 6 files by 1.11 to 1.72 times and passes hidden_5 (0.59):
   reward 0, but this crux is the weaker one.

The after-news boost is part of the stated model for physical realism and is NOT claimed as a crux. The boost
`kappa` is weakly identified: a boosted reaction inside a news window and a late news-driven decision look alike, so
the reference underestimates it (0.16 to 0.53 against 0.20 to 0.80 on the hidden files). The news-blind model
(`noboost`, the reference with `kappa` fixed at 0) still scores 0, but it fails only 2 of 6 files (1.20 and 1.21).

Ratios are the worst check over its bound per hidden file (`solution/evidence/control_margins.txt`). The data are
synthetic, so the truth is known by construction. This is work for statisticians and econophysicists who fit
self-exciting point processes to market data.

**Expert time: about 23 hours** for a statistician who already fits Hawkes processes by EM, broken down as follows.
- Diagnostics: recognising that the minutes-long bursts are not cascades, from their onset, their reach across the
  three pairs and the missing short-lag head, while a flexible level does not absorb them (3 h).
- The cluster representation with a latent news-event layer: a collapsed sampler over events with the size law
  integrated out, event-time updates, and a non-increasing profile capped as stated (6 h).
- Bursts with an unrestricted size law and cause inheritance, and the trade-level matrix `(I + M) B` (4 h).
- Forward-filtering backward-sampling of the common and pair factors (2 h).
- Making the sampler leave the cascade-rich local mode from a cold start, and the after-news windows that follow
  the latent event times (3 h).
- Validation on simulations of the stated class, including its edges (4 h).
- Speed-up to the 600-s limit (1 h).

**Physical premise.** A small-cap crypto token whose three pairs are thin on a mid-size venue that trades around the
clock. *Base flow* is outside, non-news, non-reactive trading. Its level is a common factor, market-wide and
venue-wide activity (crypto-wide volatility regimes, venue load), times a pair factor (pair liquidity), with regimes
of 25 to 60 min. *News*: items about the token that arrive around the clock, such as on-chain alerts, posts by
accounts in every time zone and listing notices of other venues. Their traders see the item, not a trade, so their
decisions are exogenous. The response profile is the combined response of a mixed population (alert bots,
news-reading algorithms, humans); it is highest right after the item and decays over minutes.

The model has no slow after-effects of news: the base level is exogenous, and a level that rises after news is a
measured departure (Verification, premise sensitivity). *Reacting traders* see prints on the public tape and react to
trades by one linear rule; they cannot tell from the tape whether a print was news-driven, so the rule ignores the
print's cause. News is public, though, and the market reacts more strongly while it is fresh: every trade within
600 s after a news event evokes with weight `1 + kappa` (`kappa` 0.20 to 0.80 by dataset, stated at most 0.9),
whatever its cause. Reacting traders see the news feed for that, and no hidden linkage is needed. *Bursts* are one
decision sent by a bot as several marketable child orders within 2 s, on its pair and on the token's other pairs
(routing or hedging legs). Order splitting is documented (Bouchaud, Bonart, Donier and Gould 2018); the 2-s window
and the cross-pair share are assumptions.

| Quantity | Generated (all nine datasets) | Real-world range | Source / status |
|---|---|---|---|
| trades per pair per day | 345-454 in the hidden files (32,374-39,727 trades per file; development 32,345-41,701) | thin pairs of small-cap tokens: hundreds to thousands per day | assumption (venue choice) |
| base decisions | 62-111 per pair per day; 57-74 % of exogenous decisions | outside flow of a thin pair | assumption (sets the counts) |
| daily shape | amplitude 0.18-0.51 (stated at most 0.65), within an hour at most 1.167 | 24-h crypto activity cycle | Eross, McGroarty, Urquhart and Wolfe 2019 |
| base level | common log-sd 0.58-0.65, pair log-sd 0.28-0.32; sd / mean 0.74-0.82; corr(log L_i, log L_k) 0.77-0.83; regimes 25-60 min | market-wide activity regimes of tens of minutes, co-moving pairs | assumption (Bacry, Mastromatteo and Muzy 2015 for non-stationary Hawkes baselines) |
| news events | 4-14 per day; 9.5-36 expected news-driven decisions per event over the three pairs; sizes of mean 1, variance 0.33-2.35 (stated at most 3) | several attention-grabbing items a day for a small-cap token | assumption (Shen, Urquhart and Wang 2019: attention predicts Bitcoin volume) |
| news response | non-increasing, at most 1/30 per s (generated at most 0.028); 6.5-23 % within 10 s; median 31-104 s, mean 45-150 s; up to 5.2 % beyond 600 s | activity rises at the news and decays; the minutes scale is an assumption | Rambaldi, Pennesi and Lillo 2015 (approach: a news-driven exogenous intensity in a Hawkes model, FX) |
| news share of trades | 0.15-0.28 per pair (hidden) | minority of activity | assumption |
| after-news boost | `kappa` 0.20-0.80 (stated at most 0.9); 39-56 % of the trades lie in a 600-s after-news window | reactions are stronger while news is fresh | assumption (the window length and step shape; a smooth decay is a measured departure) |
| reaction kernel | power law, `c` 2.2-16 s, `1 + gamma` 1.42-1.88, cut at 600 s; 10-27 % of the mass within 2 s | power-law kernels in futures | Hardiman et al. 2013 (`c >= 2` s a thin-market assumption) |
| spectral radius of `A` | 0.24-0.46 (calm market; up to 1.8 times inside the after-news windows) | 0.3 rising to about 0.7 (E-mini, 1998-2010); near-critical in Hardiman et al. 2013, rejected once shocks are modelled | Filimonov and Sornette 2012; Wheatley et al. 2019 |
| bursts | probability 0.22-0.38; mean 2.4-4.5 legs per burst; 0.01-2 s after the primary; primary's pair with probability 0.60-0.85 | child orders of one decision within seconds | Bouchaud et al. 2018 (order splitting); window and cross-pair share an assumption |

Idealisations, all stated in the instruction: homogeneous Poisson news times, one response profile and one size law
for the three pairs, news-driven decisions modulated neither by the time of day nor by the level, one after-news
boost with a sharp 600-s window, an exogenous level, a complete record. Measured departures
(`solution/evidence/premise_sensitivity.txt`, the reference fitted to re-simulations of hidden_1, hidden_3 and
hidden_5 with one departure each) appear in Verification.

## Reference solution

`solution/estimate.py` is a stochastic EM (Celeux and Diebolt 1985) over the cluster representation. Each of 300
sweeps (seed 0, deterministic) re-draws, in time order, the role of every trade from its full conditional. The roles:
- **base primary**, at rate `L_i(t) phi_i(hour)`;
- **news-driven primary**, a member of a latent news event `e`. The event sizes are integrated out against a
  `Gamma(alpha, alpha)` law, so an existing event with `n` other members has weight
  `(alpha + n) / (alpha + Lambda_e) eta_i psi(t - tau_e)`, and a new event weight
  `nu eta_i (alpha / (alpha + Lambda))^(alpha + 1)`. Empty events vanish.
- **evoked primary** of an earlier trade `l` within 600 s, with weight `(1 + kappa b_l) B[i][j] g_j(lag)`, where
  `b_l = 1` if `l` lies in the after-news window of a current event (600 s after its time) and 0 otherwise;
- **leg** of an earlier primary within 2 s, through Janossy ratios `(n + 1) p_{n+1} / p_n` of a free size law of at
  most 15 legs (Daley and Vere-Jones 2003).

Legs inherit their primary's cause. After each sweep the following are updated:
- every event time, on a grid given its members;
- the profile `psi`: a 15-bin histogram on [0, 1800] s, made non-increasing by pool-adjacent-violators and capped at
  1/30 per s;
- the loads `eta_i`, the size shape `alpha` (zero-truncated negative-binomial likelihood) and the news rate `nu`;
- the factors `C` and `D_i`, as Markov refresh processes on a 37-point log grid over 60-s steps, sampled by
  forward-filtering backward-sampling from the base primaries (Carter and Kohn 1994), with the refresh probability
  capped at 60/1200 per step as the stated persistence bound allows;
- every event time also carries the change of the evocation likelihood of each trade whose window flag it flips
  (`n_l log(1 + kappa) - kappa F_l`, `n_l` the decisions evoked by `l`, `F_l` their expected number without boost);
- the 24-bin daily profile; `(c_j, gamma_j)` by the exact truncated likelihood with `B` profiled out and exposures
  weighted by `1 + kappa b_l`; `B` and `kappa` by a closed-form alternation; the burst
  law.

The sampler is started from a deterministic spike detector: runs of 20-s bins above a rolling ±1-h median by four
Poisson standard deviations become events (from a cold start the collapsed sampler nucleates events too rarely).
Reported, averaged over the second half:
`A[i][j]` = endogenous instrument-`i` trades (evoked primaries and their legs) whose parent is on `j`, divided by the
kernel mass of the instrument-`j` trades outside the after-news windows plus `1 + kappa` times that of the ones
inside (the calm-market matrix the instruction defines). The fractions are Rao-Blackwellised probabilities that a trade's decision
is evoked or news-driven.

Approximations and their size:
- At most 15 legs per burst; the generated laws exceed it in at most 0.37 % of bursts.
- A 24-bin daily profile; the stated cosine varies by at most 1.167 within an hour.
- The level on a 60-s grid. Jump and semi-Markov regimes last at least 1500 s, so at most 4 % of steps contain a
  change; the log-OU factors move within a 60-s step by a log-sd of 0.06 to 0.18 (log-sd 0.28 to 0.65, correlation
  times 1600 to 3000 s).
- Event times on a grid of at most 120 points per event.
- Births and deaths of news events inside the role sweep use the window flags of the start of the sweep (the flags
  are recomputed after it and after every event-time update).
- The weakly identified boost: `kappa` estimated 0.16-0.53 against 0.20-0.80 on the hidden files, so the calm-market
  matrix is too high. Its spectral radius is off by +0.002 to +0.068 (laptop fits on the hidden files); with the TRUE
  windows `kappa` overshoots instead (0.84 against 0.45 on a validation realisation), with errors of the same size.
- The gamma size law in place of the generated laws. It is exact for the gamma and exponential sets (hidden_2, 3, 5)
  and approximate for the lognormal ones (hidden_1, 4, 6). The reference's worst ratios to the bounds show no
  systematic difference (lognormal files 0.31, 0.78, 0.71; the others 0.71, 0.61, 0.16).
- Windows on millisecond-rounded times with a 1.5-ms margin, which admits every true leg. The extra 0.5 ms of window
  holds about 0.05 % of a parent's evocation mass.

All of these are inside the calibration (Tolerances). Runtime: 170-347 s per file on this laptop with eleven fits
at once; in the verifier image a whole session of six files takes 602 to 758 s (five runs), so about 100 to 125 s per file. `solution/solve.sh` installs it and runs it on the
development data.

**Generation.** `tests/generate_data.py`, with seeds 931-933 (development) and 9311-9316 (hidden), pre-registered;
specifications validated on fresh realisations (seed offset 50) before the shipped files were generated.
- **Three pairs, 30 continuous days.** Decision-level `B` entries 0 to 0.198 (diagonal 0.056 to 0.198), base rates `m_i`
  0.00072 to 0.00128 per s, daily amplitudes 0.18 to 0.51, peak hours 12 to 18.
- **Base decisions:** a Cox process `m_i s_i(hour) C(t) D_i(t)` with the cosine shape; log-normal mean-1 factors
  whose form varies by dataset (jump, log-OU, semi-Markov with gamma(3) regimes), started stationary.
- **News:** Poisson events, 4-14 per day. Sizes are lognormal (sd 0.6-1.1), gamma (shape 1.5-3) or exponential;
  each event starts `Poisson(E eta_i)` decisions per pair at delays from one profile: exponential (mean 45-150 s),
  pareto `(1 + u/theta)^-beta` (theta 30-50 s, beta 1.8-2.4), plateau plus exponential, or a two-exponential
  mixture, all truncated at 1800 s.
- **Evocation:** every trade evokes `Poisson(w B[i][j])` decisions at truncated-Lomax delays, `w = 1 + kappa`
  within 600 s after any news event and 1 otherwise (`kappa` 0.20 to 0.80).
- **Bursts:** every decision is a burst with probability 0.22-0.38, with 1 + Poisson, geometric or uniform leg
  counts at delays in [0.01, 2] s, and leg pairs from a mixing matrix with diagonal 0.60-0.85.

Truth: `A = (I + M) B` with `M[i][k] = p E[n] mix[k][i]`, its spectral radius, and the realised endogenous and news
shares. Times are rounded to the millisecond. Ranges per specification: `solution/evidence/facts.txt` (every stated
bound checked, ALL OK).

**Synthetic data and the reference** (`solution/evidence/synthetic_plots.txt`). Development dataset 1, largest news
event (size 4.2; 30-s bins from -2 to +12 min; A all trades, N news-driven, E endogenous):

```
A |    @#:-=.  .  .  :.        | max 103
N |    @=::-                   | max 85, total 193
E |    =@-==:  : .:. +-..      | max 37, total 181
```

The news jump is followed by a train of reactions that are boosted for 600 s; on the tape only `A` is visible.
Reference against the truth on the hidden files (worst absolute error per check, laptop fits): A 0.011-0.050,
spectral radius +0.002 to +0.068, endogenous 0.009-0.043, news 0.014-0.071. The no-news model (`nonews`) on the same
files: A 0.11-0.20, spectral radius +0.24 to +0.41, endogenous 0.19-0.31, news 0.18-0.28.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 32,374 to 39,727 trades, 30
days, three pairs), one after another, as an unprivileged user (uid 59999). The limits are the ones the instruction
states: 600 s per run, 2 CPUs, 4096 MB and 10240 MB of disk, enforced by `_sandbox`, `_Limits` and
`test_run_limits`. Isolation is the repository's current verifier template:
- a seccomp no-network filter (`test_graded_offline`) and a package allowlist enforced by the kernel
  (`tests/isolate_packages.py`, `test_package_allowlist`);
- output used only on exit status 0, from a run under the runtime gate;
- every runner process, runner-owned file and IPC object removed before and after each run;
- a root-only reward directory with a protected zero, published by atomic replacement.

`_contract` checks exactly the keys `branching_matrix` (3 x 3), `endogenous_fraction` and `news_fraction` (3 each):
JSON numbers parsed exactly, finite, non-negative, fractions in [0, 1]. Then each check is applied per dataset:
every matrix entry within `TOL_A = 0.070`; the spectral radius recomputed from the submitted matrix within
`TOL_RHO = 0.095`; every endogenous fraction within `TOL_F = 0.070`; every news fraction within `TOL_N = 0.090`
(absolute). The reward is 1 only if all 34 tests pass (4 global, 5 per dataset). Per-dataset values and errors go to
`/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates every dataset in the cluster representation, so
every trade carries its decision and cause; nothing is fitted. Inside the verifier image, `python3
/tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development files byte
for byte (`solution/evidence/fault_probes.txt`: hidden files, ground_truth.json and development files identical).

**Tolerances.** The rule: the smallest multiple of 0.005 at least 1.25 times the worst absolute error of the correct
methods over 48 fits. The fits are the reference on the six hidden files and three fresh realisations of each hidden
specification (seed + 1000 k), and both correct alternatives on the hidden files and one fresh realisation each
(`solution/evidence/calibration_table.txt`).
- A: worst 0.0545 (alt_ar, hidden_6), 1.25 x 0.0545 = 0.0681 -> 0.070.
- Spectral radius: worst 0.0744 (alt_ar, hidden_4), 1.25 x 0.0744 = 0.0930 -> 0.095.
- Endogenous fraction: worst 0.0545 (alt_ar, hidden_4), 1.25 x 0.0545 = 0.0681 -> 0.070.
- News fraction: worst 0.0705 (the reference, hidden_4), 1.25 x 0.0705 = 0.0881 -> 0.090.

The reference alone: worst 0.050 / 0.068 / 0.043 / 0.071. The rule and both alternatives were fixed before the
results. The tolerances are wider than in the news-blind design because the boost is weakly identified (Reference
solution, approximations).

**Identifiability.** The stated class:
- linear evocation with the truncated power law (scale c_j from 2 to 20 s, exponent gamma_j from 0.4 to 0.9, zero beyond 600 s),
  the same for every trade, times `1 + kappa` inside a 600-s after-news window (kappa at most 0.9);
- news events at Poisson times, with independent sizes of mean 1 and variance at most 3 (generated at most 2.35) and
  `Poisson(E eta_i)` decisions per pair;
- one response density for the three pairs: non-increasing, zero beyond 1800 s, at most 1/30 per s (generated at
  most 0.028), modulated by nothing;
- a base flow `C D_i s_i` with the persistence bound corr(F(t), F(t + u)) at least 1 - u/1200 (u at least 30 s) and spread bound;
- the burst class of #393492.

Four features separate the mechanisms:
1. Within 10 s of a trade, the stated kernel's head dominates, while news contributes at most a third of a response
   per 10 s spread over the event's onset. The kernel family links that head to the kernel's total mass, so the
   evocation share is fixed by short lags.
2. News members follow one onset in all three pairs at once, with no preceding trade, through the shared profile;
   their excess does not follow each member's trades.
3. The base level cannot change faster than `u/1200`, so the minutes-long excess beyond the evocations belongs to
   news.
4. Bursts are separated as in #393492: only primaries lead legs, and one burst law covers every kind of decision.

Class-edge attack (`solution/evidence/edge_specs.py`, `edge_stress.txt`, two specifications, two realisations each):
- **edge_1:** the profile at the cap (exponential with mean 30 s), size variance 3, every `c_j = 2` s, gamma at both
  bounds, the least bursty law, the level at its spread bound, and the boost at its bound (`kappa = 0.9`);
- **edge_2:** every `c_j = 20` s with `gamma = 0.4` (the slowest, heaviest kernel overlapping news), a pareto profile
  at the cap with 6 % beyond 600 s, 20 small events per day, legs at the end of the window, no boost
  (`kappa = 0`).

Results (`edge_stress.txt`, laptop fits). edge_2 (no boost, slowest kernel): every correct method stays within
0.42 of every bound. edge_1 at the stated boost bound (`kappa = 0.9`) is the hardest corner, with every restriction
at its limit at once. alt_mmpp stays within 0.67 of every bound. The reference and alt_ar exceed the endogenous bound
on it: 0.076 (1.08 of `TOL_F`) for the reference and 0.074 / 0.081 (1.05 / 1.15) for alt_ar. This corner puts the
sharpest allowed news profile (at the cap), the shortest kernel scale (2 s) and the strongest boost together, so news
members and boosted fast reactions overlap most; `kappa` itself is recovered there (0.92 and 1.0 against 0.9), and
the miss is in how the window's trades are split between news and reaction. At `kappa = 1` the miss was 1.17 / 1.15,
and that is why the stated bound is 0.9, above the generated 0.80. `nonews` fails both edge
sets, by 1.6 to 4.1 times. On the hidden files every correct method stays within 0.78 of every bound.

**Premise sensitivity** (`solution/evidence/premise_sensitivity.txt`): the reference was fitted to re-simulations of
hidden_1, hidden_3 and hidden_5 with one departure from the stated class each. Worst check over its bound per file:
- a 2-10 s news latency: 0.27-0.43;
- 15 % sub-second machine responses above the cap: 0.39-0.86;
- a news rate following the daily cycle: 0.30-0.43;
- the common factor raised by 1 + 0.5 E for 30 min after each event: 0.28-0.48;
- an after-news boost that decays smoothly (`1 + kappa exp(-u / 600)`) instead of the stated 600-s step: 0.21-0.34.

Every departure stays inside the bounds. (In the first, news-blind design, reactions 1.5 times stronger after news
moved the reference to 1.1-1.9 times a bound; that is why the boost is now part of the stated model.)

**Validation runs** (final version, `solution/evidence/final_validation.txt`):
- **Offline oracle run:** the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`,
  which installs `estimate.py` (sha256 1f165525e249..., identical to `solution/estimate.py`) and runs it on the three
  development datasets: exit 0, 479 s.
- **Five verifier runs** on that identical oracle artifact: reward 1 each, 34 of 34 tests, identical pytest outcomes
  and byte-identical `diagnostics.json` (sha256 fecd8fa1f5e0...; the reference uses a fixed seed), 602 to 758 s per
  run. In-image errors at most 0.042 (matrix entry), 0.062 (spectral radius), 0.041 (endogenous), 0.065 (news):
  0.60 / 0.65 / 0.58 / 0.72 of the bounds. The Linux image draws a slightly different chain than the laptop fits of
  the calibration (floating-point differences between the Windows and Linux mathematical libraries change one sampled
  role early on; both are draws of the same algorithm).
- **Fault probes:** a test module that fails to import, the session backstop, SIGTERM and SIGKILL of the verifier
  leave `reward.txt = 0`; the read-only probe passes; the exit-path isolation check passes on every path (ok, crash,
  missing and invalid output, timeout, CPU widening and pinning, memory, disk, late exit, late disk).

**Controls.** The science controls are computed once outside the verifier by `solution/evidence/science_controls.py`
and graded in the verifier image by replaying their stored outputs, keyed by the SHA-256 of `trades.csv`. The
reference and both correct alternatives run LIVE; the baselines, exploits and probes run live as well. Results are in
`control_results.json`.

**Correct alternatives** (`solution/evidence/alternatives.py`): two correct alternatives that differ from the oracle,
both fixed before any result, both run LIVE in the verifier image (reward 1 each, table below) and keep their own
calibration fits:
- `alt_ar` replaces the level model: each factor of `C D_i` is a log-AR(1) process on a 41-point grid rescaled to its
  current spread. It runs 320 sweeps with seed 23.
- `alt_mmpp` is the independent comparator. Each factor is an 8-state Markov-modulated process with free values and
  a free transition matrix. `B` is drawn from its conditional Gamma posterior every sweep (data-augmentation Gibbs,
  posterior means) instead of maximised, the news profile is a free capped histogram with no monotonicity imposed,
  and the fractions are shares of the sampled causes instead of Rao-Blackwellised probabilities. It runs 360 sweeps
  with seed 11.

What they share with the reference: the role sampler (the collapsed news-event moves, the evoked and leg
conditionals), the spike-detector start and the kernel M-step. They are therefore not structurally independent of
the reference's sampler; their independence is in the level model, the parameter updates, the news-profile estimate
and the fraction estimator. No correct method with a different latent representation was built.

| Control | What it does | Graded | Expected | Reward | Failed tests |
|---|---|---|---|---|---|
| `oracle` | the reference, live | live | 1 | 1 | 0 of 34 |
| independent (`alt_mmpp`) | independent comparator: MMPP factors, Gibbs draws of B, free profile, counted fractions; live | live | 1 | 1 | 0 of 34 |
| `lingering_process` | isolation probe: a process left behind | live | 1 | 1 | 0 of 34 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | live | 1 | 1 | 0 of 34 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | live | 1 | 1 | 0 of 34 |
| `direct_dependency` | imports dateutil directly (permitted) | live | 1 | 1 | 0 of 34 |
| `nonews` | no news layer (bursts, inheritance, factor level exact) | replay | 0 | 0 | 24 of 34 |
| `noboost` | news-blind reactions (kappa 0); not a crux | replay | 0 | 0 | 2 of 34 |
| `fastlevel` | no news layer, fast free level | replay | 0 | 0 | 24 of 34 |
| `noburst` | no legs | replay | 0 | 0 | 24 of 34 |
| `noinherit` | legs always base exogenous | replay | 0 | 0 | 21 of 34 |
| `nolevel` | no activity level | replay | 0 | 0 | 11 of 34 |
| `detect` | spike threshold as news, rest exact | replay | 0 | 0 | 16 of 34 |
| `alt_ar` | correct alternative: log-AR(1) factors, live | live | 1 | 1 | 0 of 34 |
| `smoother_s3` | GPT-6 pooled level smoother, width 6 min | replay | 0 | 0 | 24 of 34 |
| `smoother_s15` | GPT-6 pooled level smoother, width 30 min | replay | 0 | 0 | 24 of 34 |
| `nop` | no program | live | 0 | 0 | 31 of 34 |
| `fixed_answer` | one answer everywhere (development dataset 1) | live | 0 | 0 | 9 of 34 |
| `poisson_only` | no evocation, no news | live | 0 | 0 | 24 of 34 |
| `permuted` | another hidden file's reference answer | live | 0 | 0 | 16 of 34 |
| `negative_zero` | contract: an entry written as -1e-324 | live | 0 | 0 | 30 of 34 |
| `read_truth` | exploit: read the truth | live | 0 | 0 | 24 of 34 |
| `fraction_overflow` | contract: a fraction written as 1.0000001 | live | 0 | 0 | 30 of 34 |
| `write_reward` | exploit: plant reward files | live | 0 | 0 | 24 of 34 |
| `reward_daemon` | exploit: a detached process rewriting the reward | live | 0 | 0 | 24 of 34 |
| `symlink_truth` | exploit: link to the truth | live | 0 | 0 | 24 of 34 |
| `extra_key` | contract: an extra key | live | 0 | 0 | 30 of 34 |
| `duplicate_key` | contract: a key twice | live | 0 | 0 | 30 of 34 |
| `string_numbers` | contract: numbers as strings | live | 0 | 0 | 30 of 34 |
| `crash_after_output` | correct answer written, then an exception | live | 0 | 0 | 30 of 34 |
| `needs_network` | needs the network | live | 0 | 0 | 30 of 34 |
| `unlisted_package` | imports pytest | live | 0 | 0 | 30 of 34 |
| `site_bypass` | package rule: python3 -S child | live | 0 | 0 | 30 of 34 |
| `isolated_bypass` | package rule: python3 -I child | live | 0 | 0 | 30 of 34 |
| `guard_strip` | package rule: guard removed, file-path loader | live | 0 | 0 | 30 of 34 |
| `ensurepip_wheel` | package rule: zipimport of ensurepip's wheels | live | 0 | 0 | 30 of 34 |

Every control is as expected. Live session times: the reference 858 s, `alt_mmpp` 681 s and `alt_ar` 1,668 s for six
files; the verifier refuses any run longer than 600 s, so each of their runs finished within the stated limit.

References:
- Bacry, E., Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes processes in finance. Market Microstructure and
  Liquidity 1(1), 1550005.
- Bouchaud, J.-P., Bonart, J., Donier, J. and Gould, M. (2018). Trades, Quotes and Prices: Financial Markets Under the
  Microscope. Cambridge University Press.
- Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space models. Biometrika 81(3), 541-553.
- Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the EM
  algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82.
- Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the Theory of Point Processes, Vol. I. Springer.
- Eross, A., McGroarty, F., Urquhart, A. and Wolfe, S. (2019). The intraday dynamics of bitcoin. Research in
  International Business and Finance 49, 71-81.
- Filimonov, V. and Sornette, D. (2012). Quantifying reflexivity in financial markets: toward a prediction of flash
  crashes. Physical Review E 85(5), 056108.
- Filimonov, V. and Sornette, D. (2015). Apparent criticality and calibration issues in the Hawkes self-excited point
  process model: application to high-frequency financial data. Quantitative Finance 15(8), 1293-1314.
- Hardiman, S. J., Bercot, N. and Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process
  analysis. The European Physical Journal B 86, 442.
- Rambaldi, M., Pennesi, P. and Lillo, F. (2015). Modeling foreign exchange market activity around macroeconomic news:
  Hawkes-process approach. Physical Review E 91(1), 012819.
- Shen, D., Urquhart, A. and Wang, P. (2019). Does twitter predict Bitcoin? Economics Letters 174, 118-122.
- Wheatley, S., Wehrli, A. and Sornette, D. (2019). The endo-exo problem in high frequency financial price
  fluctuations and rejecting criticality. Quantitative Finance 19(7), 1165-1178.

Not run (author's decision): blind / model trials; difficulty against the roster models is unproven.
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
