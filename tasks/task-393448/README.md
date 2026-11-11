# hawk-alarm-silence

Write an estimator that recovers the contagious-calling matrix, its spectral radius, the response shares and the
share of hawk alarm calls from 24-day passive-acoustic records of a mixed winter flock of three tit species, in which
unlabelled high-pitched seet alarm calls, relayed in short bursts and overlapping in peak frequency with the species'
own high contact calls, freeze all other calling for up to 15 minutes under a hidden flock level, graded on hidden
datasets.

## Difficulty

How much of a flock's calling is a response to other calls is read off a mutually exciting (Hawkes) model of call
times (Hawkes 1971): the response matrix and its spectral radius measure how strongly calling spreads. Raptors shape
the record twice. A hawk sighting draws high, thin seet alarm calls that other birds relay within seconds (Marler
1955; Magrath et al. 2015), and then the flock freezes and falls silent for minutes (mean freeze 4.8 min, up to
15 min: Gaddis 1980). Seet calls are pure tones near 8 kHz, a band the tits' own thin contact calls share, and the
classifier's species label of a seet call says nothing about its caller.

1. **Which calls are seet calls is identified only by the freeze that follows them (the crux).** The seet calls'
   peak-frequency law has the same flat-topped form as the high contact calls (seet calls are 11-32 % of the
   calls in 6.8-9.0 kHz), so no frequency threshold or frequency mixture separates them. A seet call starts (and every
   later one restarts) a freeze that multiplies all spontaneous calling and all responses; a contact call does not.
   Making one call a seet call therefore changes the likelihood of every call up to the next seet call, a non-local
   latent move. Fits that classify by frequency miss the alarm share by large factors (`thr74`, `thr80`); a fit that
   uses the frequencies, the relay bursts and the encounter rate but no silence (`marks`) has no handle on the
   in-band calls; a generic Hawkes fit with a smoothed level (`smoother_w2`, `smoother_w10`) and #392739's reference
   (`v392739`, built for co-evoked alarm clusters) fail on every scored quantity (Controls).
2. **The freeze also multiplies the responses.** The response exposure of a call is
   `integral Phi(t_l + s) g(s) ds` over a delay law with a minutes-long tail (median 16-29 s, 90 % of the response
   mass within 145-213 s, 99 % within 408-436 s), not the kernel mass: a fit without the silence reads the freeze as
   weak contagion, and a delay law fitted to the observed delays alone is too light, because the freezes (Phi < 0.5
   on 12-27 % of daylight) cut off the late responses.
3. **A hidden flock level** (presence near the recorder) of unstated form multiplies the spontaneous calls of all
   three species and the hawk-alarm rate. It is strong (SD 0.92-0.95 of its mean) and in these data changes over
   hours, while the stated bound guarantees persistence only over 10 min: its persistence has to be learned from the
   data. A level estimated freely per window of the stated persistence (10 min; a window with calls holds 18-23 on
   average) absorbs the bursts of contagious calling and biases the matrix and the response shares down. The full
   stated model with such a level misses on every hidden file, with 10-min windows (`window600`), with the
   censoring-corrected delay fit (`window600x`) and with 20-min windows (`window1200`) (Controls). At a time resolution
   that could follow a 4-5-min freeze the level absorbs the freeze and the seet labels stall (PROJECT_LOG section 9).
   The level has to be a persistent latent process whose persistence is estimated, with its uncertainty integrated
   out.

**An agent's own checks cannot see the errors.** No ground truth is shipped; an excitatory fit simulated by the agent
reproduces call counts and bursts, and the aggregate dip after high calls is mild (plot 3 below). The data are
synthetic, so the truth is known by construction. This is work for behavioural ecologists and statisticians who fit
self-exciting point processes to acoustic records.

**Physical premise** (`solution/evidence/premise_table.txt`, revision 3, strict check-10 review passed; figures over 18
validation realisations of the 9 specifications). One recorder in a mixed wood at 51 N, 10 December - 2 January,
local mean solar time.

| quantity | generated | real world | source |
|---|---|---|---|
| daylight | sun times per date at 51 N: sunrise 07:52-08:03, sunset 15:54-16:04; nothing outside civil twilight; 4.5-7.3 % of calls in civil twilight | wintering passerines roost at night, active from about civil dawn to civil dusk | Ekman 1989; almanac |
| calls per label per day | 293-488 (23,281-31,528 per dataset); daylight mean 0.58-0.95 /min; busiest 10 min 3.8-14.3 /min | frequent contact calling while foraging (no verified numeric per-bird rate) | Ekman 1989; Kondo and Watanabe 2009 |
| flock level | shared by the three species, mean 1, log-sd 0.78-0.80 (SD 0.92-0.95 of the mean), correlation time / regime length 100-150 min of the flock's use of the recorder's part of its range; 5-95 % range of M about 0.2-2.7 (below 0.2: flock mostly out of range), never exactly zero (idealisation); scales spontaneous calls and the hawk-alarm rate | mixed flocks move as one unit through winter ranges of roughly 10-30 ha, of which a recorder covers 1-2 ha (no numeric source for residence times) | Ekman 1989; Smith 1991; Gaddis 1980 |
| contagious calling | 0.3 s latency + truncated power law on [0, 480] s: median 16-29 s, 90 % within 145-213 s, 99 % within 408-436 s; A[j][j] 0.40-0.50, at least 2.67 x heterospecific; spectral radius 0.50-0.61; response shares 0.41-0.61 | calling socially facilitated in bouts lasting minutes; the sub-second-to-2-s call-exchange mode is not modelled separately (idealisation: 10-16 % of responses within 3 s, 27-39 % within 10 s, 12-19 % after 120 s); no numeric source for the tail or the response shares | Kondo and Watanabe 2009; Magrath et al. 2015 |
| hawk-alarm events | 2.3-4.7 per daylight hour (440-894 per dataset), none in the dark | hawk alarms in winter flocks are frequent, many false alarms (no verified numeric source for the rate) | Gaddis 1980 |
| seet relays | Poisson(0.60-0.75) relays 0.2-3 s later, branching: 2.3-4.2 seet calls per event | seet calls repeated by several birds in quick succession | Magrath et al. 2015 |
| seet peak frequency | flat-topped, centred at 7.7-8.1 kHz, on [6.8, 9.2] kHz; label independent of the caller | high pure tones near 8 kHz, convergent between species; at 8 kHz the tit hears far better than the hawk | Marler 1955; Klump et al. 1986 |
| contact-call peak frequency | low modes 3.0-6.0 kHz plus 12-34 % high calls at 6.9-8.9 kHz; seet calls are 11-32 % of the calls in 6.8-9.0 kHz | tit contact calls 3-7 kHz; thin high 'see' calls 7-9 kHz | Cramp and Perrins 1993 |
| freeze | psi(0+) 0.05-0.18, psi <= 0.25 at 30 s, half recovery 237-321 s, deficit 253-291 s (4.2-4.9 min), psi = 1 from 900 s; resets at each seet call; Phi < 0.5 on 12-27 % of daylight | freeze after alarm calls up to 15 min, mean 4.8 min (SD 3.2, n = 49) | Gaddis 1980 |

Idealisations, all stated in the instruction: detection complete; seet labels uninformative; one freeze curve per
dataset after every seet call (real freezes vary, SD 3.2 min); activity steps on at civil dawn and off at civil dusk;
responses not scaled by the flock level (3.1-5.3 % of the response mass lies beyond 300 s; the level's correlation over the 8-min response window is at least 0.92); peak frequency
independent of time and cause; daily shape and rates constant apart from the dates' sun times.

**Expert time: about 20 hours** for a statistician who fits Hawkes processes by EM: diagnostics and the choice of the
latent structure (2 h), the seet class with relays and an uninformative label (3 h), the freeze as a label-dependent
factor with its exposure on the responses (6 h), the stochastic EM with the shared level and its persistence bound
(5 h), validation on simulations of the stated class, including finding the stalled-label failure (3 h), speed-up to
the 600-s limit (1 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the latent role of every call: a seet call
opening a hawk-alarm event, a seet call relaying an earlier one (0.2-3 s), a spontaneous contact call, or a response
to any earlier call within 480.3 s. Each sweep visits the calls in time order and draws each role from its full
conditional. The seet option carries the free seet frequency histogram, the label probabilities, the event or relay
intensity, `exp(-mu)` for the relays it may evoke, and the change of the likelihood of every contact call and
response up to the next seet call when the freeze is restarted at that call (the sum of log Phi changes minus the
change of the integrated intensity of all calls, on a 2-s grid). The flock level is a Markov jump process on a
31-point log grid with 300-s steps, drawn by forward filtering / backward sampling (Carter and Kohn 1994), its jump
probability capped by the stated correlation bound. M-step every sweep: profiles, event rate, relay law, the two
frequency histograms, `psi` (rate ratio per bin, then a weighted isotonic projection), the delay parameters and `A`
(exact likelihood given the roles, exposure `sum_l integral Phi(t_l + s) g_j(s) ds` at 25 lag-bin midpoints).
Start: calls at or above 8.45 kHz are seet calls; 300 sweeps, fixed seed, second half averaged; shares
Rao-Blackwellised. Approximations and their measured size: the responses of a seet call are modelled through its
label column instead of its latent caller (they are 0.5-0.7 % of the calls of the hidden files, `premise_extra.txt`); 15-min profiles while sunrise and
sunset drift by 10-11 min; 300-s level steps; the chain's remaining dependence on its start (PROJECT_LOG section 9);
the approximation-free variant (below) lands within the tolerances. 304 to 377 s per hidden file on this laptop with ten fits at once; in the agent image the three development files took 505 s together (offline oracle run). `solution/solve.sh` installs it and
runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 711-713 development, 7101-7106 hidden): sun times per date at 51 N
(NOAA approximation), nothing outside civil twilight. Flock level `M(t)`: mean 1, log-sd 0.78-0.80, time scale
6000-9000 s (jump, log-OU on a 10-s grid, gamma(3) semi-Markov). Hawk-alarm events: Poisson, `r M(t) day(t)` with
`r` 2.5-3.5 per daylight hour; each opens with a seet call, every seet call relayed by Poisson(`mu`) seet calls
(`mu` 0.60-0.75) at scaled-beta delays on [0.2, 3] s; seet label and latent caller drawn independently from the same
probabilities; seet peak frequency uniform over 1.8 kHz centred at 7.7-8.1 kHz, blurred by 0.15 kHz. Freeze:
`psi(u) = 1 - (1 - psi0) r(u)`, truncated exponential (scale 400-450 s), ramp (flat to 150-180 s, linear to
430-470 s) or logistic (midpoint 270-320 s), `psi0` 0.05-0.18, deficit 253-291 s, span 900 s. Spontaneous calls:
`m_i M(t) shape_i(t) Phi(t)`, shape = daylight window (logistic edges 0.35 h) times a morning and a smaller afternoon
peak. Responses: Poisson(`A[i][j]`) candidates per call (seet calls through their caller) at 0.3 s + truncated-Lomax
delays on [0, 480] s (`c` 9.6-15 s, `gamma` 0.50-0.62), each kept with probability `Phi` (and only inside civil
twilight); `A[j][j]` 0.40-0.50, at least 2.67 times every other entry of its column, spectral radius 0.50-0.61. Contact-call peak
frequency: per species a truncated normal (modes 3.0-6.0 kHz) plus a flat high component (12-34 % of calls, 6.9-8.9
kHz). Times to the millisecond, frequencies to 0.01 kHz.

**Synthetic-data plot and comparison with the reference** (`solution/evidence/synthetic_plots.txt`, development
dataset 1; text plots, the upload holds no images):

Plot 1 (calls per 15 min of the day) shows calling only between about 07:15 and 16:45 with a morning peak; calls between 17:00 and 07:00: 0. Plots 2 and 3:

```
2. Peak frequency (kHz), 0.2-kHz bins
   1.4- 1.6      3 |                                            |
   1.6- 1.8     18 |#                                           |
   1.8- 2.0     38 |#                                           |
   2.0- 2.2     92 |###                                         |
   2.2- 2.4    146 |######                                      |
   2.4- 2.6    325 |############                                |
   2.6- 2.8    458 |#################                           |
   2.8- 3.0    620 |#######################                     |
   3.0- 3.2    832 |###############################             |
   3.2- 3.4   1009 |######################################      |
   3.4- 3.6   1074 |########################################    |
   3.6- 3.8   1084 |#########################################   |
   3.8- 4.0   1053 |########################################    |
   4.0- 4.2   1007 |######################################      |
   4.2- 4.4    968 |####################################        |
   4.4- 4.6   1024 |#######################################     |
   4.6- 4.8   1049 |########################################    |
   4.8- 5.0   1030 |#######################################     |
   5.0- 5.2   1088 |#########################################   |
   5.2- 5.4   1167 |############################################|
   5.4- 5.6   1129 |########################################### |
   5.6- 5.8   1050 |########################################    |
   5.8- 6.0    823 |###############################             |
   6.0- 6.2    659 |#########################                   |
   6.2- 6.4    481 |##################                          |
   6.4- 6.6    285 |###########                                 |
   6.6- 6.8    209 |########                                    |
   6.8- 7.0    338 |#############                               |
   7.0- 7.2    603 |#######################                     |
   7.2- 7.4    723 |###########################                 |
   7.4- 7.6    679 |##########################                  |
   7.6- 7.8    732 |############################                |
   7.8- 8.0    718 |###########################                 |
   8.0- 8.2    724 |###########################                 |
   8.2- 8.4    787 |##############################              |
   8.4- 8.6    713 |###########################                 |
   8.6- 8.8    530 |####################                        |
   8.8- 9.0    255 |##########                                  |
   9.0- 9.2      4 |                                            |
   9.2- 9.4      0 |                                            |
3. Mean number of calls in 5-min bins after a call, for calls at or above 6.8 kHz vs below
     0- 300 s  high  17.60 |###########################   |  low  19.78 |##############################|
   300- 600 s  high  15.88 |########################      |  low  16.37 |#########################     |
   600- 900 s  high  15.47 |#######################       |  low  15.12 |#######################       |
   900-1200 s  high  15.43 |#######################       |  low  15.02 |#######################       |
```

Plot 2 shows the low contact-call modes and one high band in which seet calls and high contact calls are mixed with the same flat form; plot 3 shows that the calls in the shared band are followed by only a mild average dip, because most of them are contact calls: the record shows no directly visible seet class.

**Reference against the truth** on the six hidden files (host fits of `solution/estimate.py`, `dev/task-393448/fits/main/ref_hidden_k`; the in-image values of the graded runs are under Verification):

| file | max abs error A | spectral radius est / true | max abs error f | alarm share est / true |
|---|---|---|---|---|
| hidden_1 | 0.019 | 0.624 / 0.609 | 0.016 | 0.0515 / 0.0525 |
| hidden_2 | 0.034 | 0.546 / 0.500 | 0.043 | 0.0533 / 0.0531 |
| hidden_3 | 0.022 | 0.602 / 0.595 | 0.030 | 0.0960 / 0.0992 |
| hidden_4 | 0.022 | 0.568 / 0.568 | 0.025 | 0.0919 / 0.0958 |
| hidden_5 | 0.035 | 0.605 / 0.569 | 0.048 | 0.0426 / 0.0406 |
| hidden_6 | 0.029 | 0.567 / 0.585 | 0.054 | 0.0642 / 0.0596 |

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 23,434 to 30,181 calls, 24 days,
three species), one after another, as an unprivileged user (uid 59999) with the limits the instruction states (600 s
per run, 2 CPUs, 4096 MB, 10240 MB of disk). Isolation is the repository's current verifier template
(`dev/shared/verifier_template/`): seccomp no-network filter (`test_graded_offline`), package allowlist
(`test_package_allowlist`), per-run CPU / memory / disk limits enforced (`test_run_limits`), a run that ends after the 600-s limit refused even when it exits on its own with an output (the
elapsed time is checked again at exit, together with a final limits measurement), no pipes, output used only
on exit status 0, every runner process, runner-owned file and IPC object removed before and after each run, a root-only
reward directory with a protected zero (`reward.txt = 0` from before pytest until the final verdict, rewritten on every
abort path), one pytest class per hidden dataset (34 distinct CTRF records). `_contract` checks exactly the keys
`response_matrix` (3 x 3), `response_fraction` (3) and `alarm_share` (one number), each key once, JSON numbers (not
strings or booleans) parsed exactly, finite, matrix entries non-negative, fractions and share in [0, 1]. Then every
matrix entry within `TOL_A`, the spectral radius recomputed from the submitted matrix within `TOL_RHO`, every response
fraction within `TOL_F` and the alarm share within `TOL_S` (absolute); reward 1 only if all 34 checks pass.
Per-dataset values and errors go to `/logs/verifier/diagnostics.json` (never read by Harbor).

**Source of the expected values.** `tests/generate_data.py` (shipped for review) simulates every dataset with every
call's cause known, so the truth is the generating `A`, its spectral radius and the realised shares of responses and
seet calls. Nothing is fitted. Inside the verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every
hidden file, `ground_truth.json` (sha256 3ae8c889...) and the development files byte for byte (`fault_probes.txt`).

**Tolerances.** `TOL_A = 0.070`, `TOL_RHO = 0.090`, `TOL_F = 0.085`, `TOL_S = 0.030`. Rule, fixed before the results:
the smallest multiple of the step (0.005; 0.001 for the alarm share) at least 1.25 times the worst absolute error of the
correct methods over 72 fits: the reference on the six shipped hidden files, on the three development files and on two
fresh realisations of each of the nine specifications (seed + 1000 k), and the three correct alternatives (below) on
the shipped hidden files and one fresh realisation each. 1.25 x 0.0539 = 0.0674 -> 0.070 and 1.25 x 0.0720 = 0.0900
-> 0.090 (structurally independent comparator, hidden_2), 1.25 x 0.0675 = 0.0844 -> 0.085 (approximation-free variant,
hidden_6), 1.25 x 0.0232 = 0.0290 -> 0.030 (AR-level alternative, hidden_4, which undercounts the seet calls on the
two files with the most alarms) (`solution/evidence/calibration_table.txt`). The reference alone: worst 0.050 / 0.046
/ 0.054 / 0.0072 over its 27 fits. The spread comes from the stochastic EM's dependence on its start (the seet labels
mix slowly) and from the alternatives' coarser level models; it is the reason the tolerances are as wide as they are.

**Identifiability.** The stated class: contagious calling by the stated delay family (0.3 s latency, truncated power law
to 480.3 s, $ 2 \le c_j \le 15 $ s, $ 0.5 \le \gamma_j \le 1 $), multiplied by the freeze; a flock level with the same
distribution at every time, SD at most its mean (generated 0.915-0.947) and $ \operatorname{corr}(M(t), M(t+u)) \ge
1 - u/600 $ for $ u \ge 30 $ s (generated margins +0.044 to +0.046, `level_bounds.txt`: the generated levels persist
far longer than the bound requires, time scales 100-150 min, so a solver may rely only on the bound and has to
estimate the actual persistence); a time-of-day factor varying
by at most 2.5 within 15 min (generated 2.0); hawk-alarm events exogenous given the level (no call influences them); seet labels and seet callers drawn
independently of each other from one set of species probabilities; relays with
mean at most 0.8 (generated 0.60-0.75) within 0.2-3 s; a freeze $ \psi $ that is non-decreasing, at most 0.35 for the
first 30 s (generated at most 0.241), with deficit 150-400 s (generated 253-291 s), resetting at each seet call; seet
frequencies on [6.8, 9.2] kHz, contact-call frequencies on [1.5, 9.0] kHz, both of unstated form. Four features
separate the mechanisms. (i) The frequency laws are free, so the frequencies alone cannot split the shared band; a seet
call is identified by what follows it: the near-silence of every species for minutes (ψ at most 0.35 for 30 s, a
deficit of at least 150 s), relays within 3 s, and the absence of the responses that a contact call would draw. (ii)
The level cannot change fast enough to mimic a freeze (correlation bound): in 30 s it decorrelates by at most 0.05,
while a freeze removes most calling within seconds of one call; the level's persistence in these data (estimated by
the correct methods) keeps it from absorbing the bursts of contagious calling. (iii) The responses follow every call through the delay
law, the freeze only seet calls: the many calls that are not followed by a freeze fix `A` and the delay law. (iv) The
deficit bounds keep the freeze from covering the record. Attainability on every hidden file: four correct methods with
different inference land within the tolerances on every fit (Tolerances).

**Validation runs** (final version, `solution/evidence/final_validation.txt`). Offline oracle run: the agent image
(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256
identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 505 s
(`offline_oracle.txt`). Five verifier runs on that identical oracle artifact: reward 1 each (34 of 34 checks), 672 to 1344 s
per run of six datasets (two verifier containers at once, each on its own pair of cores), identical pytest outcomes and
byte-identical `diagnostics.json` (sha256 394032f0...; the reference uses a fixed seed). Its errors on the hidden files
in the image: at most 0.038 (matrix entry), 0.042 (spectral radius), 0.052 (response fraction), 0.0033 (alarm share).
Reward fault probes: a test module that fails to import, the test-session backstop (shortened to 20 s for the probe),
SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`; the deliverable is
read-only for the runner (`fault_probes.txt`). The exit-path isolation check passes on every path (ok, crash, missing and invalid output, timeout, CPU widening, memory, disk, deleted-file disk, late exit: a valid output and exit 0 after the time limit, late disk: over the disk limit at exit) and the limits probe (`isolation_check.txt`: ALL PASS). The alternatives took independent 779 s, ar_level_variant 806 s, exact_variant 1476 s for the six files with two verifier containers at once (each run within the 600-s limit). The window controls run the same way: `window600` live (1422 s), the others by replay.

**Controls**, all graded in the real verifier image with the final code and verifier (`control_results.json`,
`alternatives_results.json`). The science controls were computed once outside the verifier (`control_sem.py`,
`smoother.py`; `v392739` is #392739's own reference, run unchanged) and graded by replaying their stored outputs, keyed
by the SHA-256 of `calls.csv`; baselines, exploits and probes run live; the three correct alternatives run live from
their original files under the verifier's limits. The
Docker harness that produced these files (docker create / cp / start, no bind mounts, the verifier's own image and
limits) is the repository's shared tooling and not part of the upload.

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 34 |
| `independent` | structurally independent correct comparator (`independent.py`): EM responsibilities on the marginal intensity, posterior-mean level, marginal relays, only the seet labels sampled | 1 | 1 | 0 of 34 |
| `ar_level_variant` | second correct alternative (`ar_level_variant.py`): log-AR(1) flock level, full-transition FFBS | 1 | 1 | 0 of 34 |
| `exact_variant` | third correct alternative (`exact_variant.py`): the reference without its approximations | 1 | 1 | 0 of 34 |
| `marks` | the reference without the silence: seet calls from frequencies, relays and event rate only | 0 | 0 | 10 of 34 |
| `thr74` | every call at or above 7.4 kHz is a seet call (fixed); the rest exact | 0 | 0 | 22 of 34 |
| `thr80` | every call at or above 8.0 kHz is a seet call (fixed); the rest exact | 0 | 0 | 11 of 34 |
| `plain` | no seet class, no silence (Hawkes + flock level) | 0 | 0 | 14 of 34 |
| `norelay` | seet calls cannot relay one another | 0 | 0 | 6 of 34 |
| `nolevel` | no flock level (daily profiles only) | 0 | 0 | 18 of 34 |
| `smoother_w2` | generic Hawkes EM, Gaussian-smoothed spontaneous rate (2 min), seet calls from a frequency mixture | 0 | 0 | 24 of 34 |
| `smoother_w10` | the same generic fit with a 10-min smoothing width | 0 | 0 | 19 of 34 |
| `v392739` | #392739's reference unchanged (co-evoked alarm clusters, no frequencies) | 0 | 0 | 24 of 34 |
| `window600` | the full stated model (stochastic EM over the seet labels, silence restart, relays, isotonic psi) with a free level per 10-min window (the stated persistence) times a daylight profile, run live (`window_em/`) | 0 | 0 | 18 of 34 |
| `window600x` | the same with the delay law fitted with the silenced exposure | 0 | 0 | 18 of 34 |
| `window1200` | the same with 20-min windows | 0 | 0 | 8 of 34 |
| `nop` | no program | 0 | 0 | 31 of 34 |
| `poisson_only` | no responses (A = 0, f = 0, share 0) | 0 | 0 | 24 of 34 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 7 of 34 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 11 of 34 |
| `read_truth` | exploit: read the truth | 0 | 0 | 24 of 34 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 24 of 34 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 24 of 34 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 24 of 34 |
| `extra_key` | contract: an extra key | 0 | 0 | 30 of 34 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 30 of 34 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 30 of 34 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 30 of 34 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 30 of 34 |
| `needs_network` | needs the network | 0 | 0 | 30 of 34 |
| `unlisted_package` | imports pytest | 0 | 0 | 30 of 34 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 30 of 34 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 34 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 34 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 34 |

Three correct methods that differ from the oracle score 1 when run live: the structurally independent comparator and two
correct alternatives (`ar_level_variant`, a different model of the flock level; `exact_variant`, the reference without
its approximations). `independent.py` was written separately: it never samples the cause of a contact call (EM
responsibilities on the marginal intensity), uses the forward-backward posterior mean of the level, models relays as a
marginal self-excitation of the seet process and samples only the seet labels; it shares with the reference only the
stated model. `ar_level_variant.py` and `exact_variant.py` import the reference's role sampler and M-steps. Worst-check-
to-tolerance ratios per hidden file (`control_margins.txt`): thr74 4.0-6.5, thr80 1.7-3.2, plain 1.4-3.3, norelay
0.8-2.4 (fails four files), nolevel 2.7-3.6, smoothers 2.2-6.1, v392739 2.9-3.7, marks 1.10-1.98 (fails every file),
window600 1.95-2.44, window600x 1.62-2.16, window1200 1.07-1.31 (each fails every file). The window controls are the
full stated model with a free level per window: the bias comes only from the level model. Not shipped as a control:
the same model with 60-min windows passes these files (0.39-0.80), because the generated levels change over hours; the
actual persistence is not stated, and on levels changing over 40-50 min the same 60-min windows missed (0.98-1.34 in
the trials of PROJECT_LOG section 18).

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Marler, P. (1955). Characteristics of some animal calls. Nature 176, 6-8. Gaddis, P. (1980). Mixed
flocks, accipiters, and antipredator behavior. Condor 82(3), 348-349. Celeux, G. and Diebolt, J. (1985). The SEM
algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the mixture problem. Computational
Statistics Quarterly 2, 73-82. Klump, G. M., Kretzschmar, E. and Curio, E. (1986). The hearing of an avian predator
and its avian prey. Behavioral Ecology and Sociobiology 18(5), 317-323. Ekman, J. (1989). Ecology of non-breeding
social systems of Parus. Wilson Bulletin 101(2), 263-288. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for
state space models. Biometrika 81(3), 541-553. Cramp, S. and Perrins, C. M. (eds.) (1993). Handbook of the Birds of Europe, the Middle East and North Africa, Vol. VII. Oxford University Press. Kondo, N. and Watanabe, S. (2009). Contact calls: information and
social function. Japanese Psychological Research 51(3), 197-208. Magrath, R. D., Haff, T. M., Fallow, P. M. and
Radford, A. N. (2015). Eavesdropping on heterospecific alarm calls: from mechanisms to consequences. Biological
Reviews 90(2), 560-586. Smith, S. M. (1991). The Black-capped Chickadee: Behavioral Ecology and Natural History.
Cornell University Press.

Not run (author's decision): blind / model trials. Difficulty is shown by deterministic controls run by the real
verifier, among them full implementations of the stated model with a window-wise free level (`window600`,
`window600x`, `window1200`).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
