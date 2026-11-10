# salience-latency-cascades

Write an estimator that recovers the reply matrix, the variance of an unrecorded per-call urgency and the exponent by
which urgency shortens reply delays, from 30-day passive-acoustic records of three songbird species, with unlabelled
co-evoked calls and an unknown hourly calling profile, graded on hidden datasets.

## Difficulty

Call exchanges among birds are analysed as mutually exciting (Hawkes) point processes of call onsets (Stowell et al.
2016). Calls differ in urgency: a threat-graded alarm recruits more birds than a contact call (Templeton et al. 2005),
and an urgent signal is acted on sooner (Leavesley and Magrath 2005). In this task each call carries an unrecorded
urgency $ \nu $ (mean 1, law not given) that does both: it multiplies the expected number of replies, and it shrinks
the scale of the reply delay to $ c_j \nu^{-\beta} $ above a 0.5-s minimum latency. The scored outputs are the reply
matrix $ A $, its spectral radius, $ \operatorname{Var}(\nu) $ and the latency exponent $ \beta $.

1. **Urgency sets the reply speed.** Standard Hawkes models use one delay law per evoking species, the same for every
   evoking call. The delay form here borrows Pieron's law (latency = floor + scale x intensity^(-beta); Pieron 1914),
   with urgency in place of stimulus intensity. Here the pooled delay law is a scale mixture over the
   latent urgency; the urgency is seen only through the number of a call's replies, and replies are not labelled with
   their parent. A program that ignores the coupling reports $ \beta = 0 $; holding $ \beta = 0 $ in the reference
   (`beta0`) also biases the variance (the extra spread of the delays is absorbed by the urgency law) and fails four
   of six hidden files, by 1.94 to 3.06 times a tolerance (it passes hidden_5, where $ \beta = 0 $, and hidden_2 at
   0.97). Any constant fails: the hidden $ \beta $ are 0 to 0.95.
2. **Co-evoked calls.** A disturbance behind a spontaneous call sometimes prompts one or more further calls of any species
   0.01-2 s later. Fast replies of urgent calls (Lomax scale down to 0.76 s above the 0.5-s floor) fall in the same window,
   so co-evoked calls mimic the latency signature of urgency and vice versa. Leaving them out (`nocm`) fails five of six files (1.02 to 2.53 times a
   tolerance, mostly the matrix and spectral radius; passes hidden_1 at 0.75).
3. **Latent structure only.** The parent of a reply is not recorded, so $ \beta $ is read from the
   latent reply structure: over fresh realisations of the hidden specifications the correct methods scatter by 0.1-0.25
   (`calibration_table.txt`), the answer must come from a full latent-structure fit, and a pooled smoother has no handle on it (`smoother_w2`, `smoother_w8` fail all six files at 3.1 to 4.5 times a tolerance; the variance comes out 83-92 %
   too low).

The data are synthetic, so the truth is known by construction. This is work for behavioural ecologists and
statisticians who fit self-exciting point processes to communication data.

**Physical premise.** Story: one recorder in woodland, three resident songbird species (at least five birds of each
within its 50-m detection radius), contact and alarm calls, 30 days around the summer solstice. Full table with every
generator effect, sources and review history: `solution/evidence/premise_table.txt`.

| Quantity | Generated | Real-world | Citation |
|---|---|---|---|
| calls | 1,280-1,730 per day per dataset, near-silent nights (2 % of the peak hourly rate), dawn peak, weaker dusk peak | dawn chorus, dusk activity, quiet nights | Staicer et al. 1996 |
| co-evoked calls | 0.04-0.08 bursts per spontaneous call, mean burst size 1.5-2.0 calls, 0.01-2 s later; 3-10 % of calls | several species call within seconds of a shared disturbance | Magrath et al. 2015 |
| replies per call | column sums of $ A $ 0.40-0.55, spectral radius 0.40-0.53 (mean cascade about 2 calls) | call answering and vocal contagion, not long bouts | Todt and Naguib 2000 |
| urgency | mean 1, variance 1.21-2.28, maximum 4-8 | threat-graded alarms recruit more responders | Templeton et al. 2005 |
| reply latency | at least 0.5 s; median over all replies 2.5-6.2 s; 9-22 % within 1 s, 4-8 % after 60 s | answers 0.15-1 s in tight exchanges, contagion over seconds to minutes | Stowell et al. 2016; Hultsch and Todt 1982 |
| urgency and latency | $ \beta $ 0-0.95: median delay to a call of urgency 1 vs 4 from 4.4 vs 3.1 s ($ \beta $ 0.3) to 6.0 vs 2.0 s ($ \beta $ 0.95) | urgent alarms draw a faster response; no numeric source for vocal reply latency, so the effect size is an assumption | Leavesley and Magrath 2005 |

Idealisations, all stated in the instruction or listed here: linear replies given the urgency; urgencies independent
between calls (a reply does not inherit the urgency of the call it answers); one exponent for the three species;
complete detection with emission times (sound travel within 50 m is at most 0.15 s); hourly-constant spontaneous rates
repeating every day; a hard 0.5-s floor; no individual refractoriness (5.3-15.7 % of the consecutive same-species
intervals are shorter than 0.8 s, per species and file; they come from different birds). Replies with a delay scale above 30 s are at most 3.3 % of all replies (above 100 s: 0.16 %):
calls of very low urgency draw almost no replies.

**Expert time: about 22 hours** for a statistician who already fits Hawkes processes by EM:
- diagnostics: hourly profile, co-evoked window, the fast-follower signature of urgency (2 h);
- latent-cause sampler with co-evoked bursts (Janossy ratios) and a free urgency law (5 h);
- the urgency-dependent delay kernel: salience-marginal likelihood with gradient, joint (c, gamma, beta) fit (5 h);
- finding why the chain drifts along the c-beta-urgency ridge and fixing the fit (3 h);
- validation on simulations of the stated class, including beta near 0 and near 1 (5 h);
- speed-up to fit the 600-s limit (2 h).

## Reference solution

`solution/estimate.py` is a Monte Carlo EM (Wei and Tanner 1990) with an uncollapsed data-augmentation Gibbs sampler
(Tanner and Wong 1987) over the exact latent structure.
- **Causes.** Every call is a spontaneous head, a co-evoked member of an earlier head within 2 s, or a reply to an
  earlier call within 600 s. Causes are resampled in time order given the sampled urgencies; a head's burst factor is
  the Janossy ratio $ (n+1) p_{n+1} / p_n $ of its free size law (Daley and Vere-Jones 2003).
- **Urgency.** Each call's urgency is drawn on a grid (0 plus 36 log-spaced points on [0.05, 10]) from its posterior
  given its reply count, the delays of its replies under its own scaled kernel and its censored exposure. The law is
  the average grid posterior (nonparametric EM step, Lindsay 1995).
- **Delay parameters.** $ (c_j, \gamma_j, \beta) $ maximise the urgency-marginal likelihood of the current reply
  assignment (each evoking call's urgency integrated over the grid law), by L-BFGS-B with an analytic gradient. The fit's box ($ 2 \le c_j \le 20 $, $ 0.7 \le \gamma_j \le 1.5 $) is
  wider than the stated class ($ 2.5 \le c_j \le 18 $, $ 0.75 \le \gamma_j \le 1.45 $).
- **Run.** 400 sweeps, fixed seed, second half averaged, 540-s guard. In the verifier image (2 CPUs) a verifier run of
  the six hidden datasets took 620 to 758 s, about 100-130 s per dataset with another container alongside (limit 600 s),
  so the guard never stopped a chain: all five verifier runs gave byte-identical outputs.
- **Approximations and their size.** Bursts capped at 10 calls; the urgency grid; the delay refit every second sweep
  after sweep 40; end-of-record truncation of replies ignored in the delay fit (parents in the last 600 s of 30 days,
  0.02 % of the record). `exact_variant` relaxes the first three (bursts up to 15, a 64-point grid, a refit every sweep); its answers
  differ from the reference's by at most 0.005 (matrix entry), 0.002 (spectral radius), 2.5 % (variance) and 0.08
  ($ \beta $).

`solution/solve.sh` installs the reference and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 44501-44503 development, 44511-44516 hidden), cluster representation,
so every call carries its cause:
- **Spontaneous calls.** Poisson per species, rate constant within each clock hour and the same every day: a daylight
  profile (logistic sunrise 05:00 and sunset 20:00, dawn peak 05:30-07:00, dusk peak at 0.3-0.6 of it, day plateau
  0.2-0.35, night 2 % of the peak), peak 0.0072-0.0106 calls/s per species.
- **Co-evoked calls.** With probability 0.04-0.08 a spontaneous call heads a burst of $ 1 + $ Poisson(0.7-1.0),
  geometric (mean 1.5-1.8) or uniform (1-3) calls; species from a row of a mixing matrix (diagonal 0.6-0.85) picked by
  the head's species; delays exponential (scale 0.4-0.8 s), uniform or scaled beta on [0.01, 2] s.
- **Urgency.** Per call, i.i.d. from $ 8 \cdot $ Beta($ a $, $ 7a $) ($ a $ 0.3-0.6), a log-normal ($ \sigma $
  1.3-1.4) truncated and rescaled to mean 1, or atoms ({0, 1, 4}, {0, 0.5, 2, 5}). Exact variance in closed form.
  Every law has at least two positive values (with one, $ c_j $ and $ \beta $ cannot be separated).
- **Replies.** Poisson($ \nu A[i][j] $) per replying species, delay $ 0.5 + $ Lomax($ c_j \nu^{-\beta} $,
  $ \gamma_j $) truncated at 600 s; $ c_j $ 3-16 s, $ \gamma_j $ 0.80-1.35; replies are answered in turn.
- Hidden files: 38,388-50,810 calls; $ \beta $ 0.85, 0.30, 0.95, 0.60, 0.00, 0.75; $ \operatorname{Var}(\nu) $ 1.21,
  1.21, 2.28, 1.80, 2.06, 1.27; spectral radius 0.400-0.527. Times rounded to the millisecond.

**Synthetic data and comparison with the reference.** Text plots, because the upload holds code and data files only
(`solution/evidence/synthetic_plots.py`, output in `synthetic_plots.txt`).

Calls per clock hour over the 30 days, development dataset 1 (species 0, 1, 2; every second hour shown):

```
00h  |    64    39    61 |#
02h  |    54    33    48 |#
04h  |   382   311   505 |##########
06h  |  1960  1941  2387 |##################################################
08h  |   769   829   835 |###################
10h  |   571   536   701 |##############
12h  |   606   495   656 |##############
14h  |   642   571   765 |################
16h  |  1027   753  1005 |######################
18h  |  1638  1414  1993 |########################################
20h  |   236   266   339 |#######
22h  |    48    42    33 |#
```

The latency signature of the crux, read from the calls alone: the median lag from a call to the first call after
0.5 s, by the number of calls in the next 60 s (`#` observed, `.` a Poisson process with the same hourly rates).
Calls followed by many calls (more urgent on average) are followed sooner, and more steeply with larger $ \beta $:

```
             dataset_1 (beta 0.70)               dataset_3 (beta 0.95)
followers    observed   Poisson                  observed   Poisson
   1         21.45 s    30.71 s                  21.14 s    30.07 s
   2          9.42 s    17.60 s                   8.02 s    18.17 s
   3-4        4.92 s    11.71 s                   3.81 s    11.72 s
   >=5        2.15 s     7.53 s                   1.70 s     7.46 s
```

The reference on the hidden sets against the truth, from the verifier's `diagnostics.json` (identical in all five
runs):

| Hidden set | Calls | Var: estimate / truth | $ \beta $: estimate / truth | Spectral radius: estimate / truth | Largest matrix error |
|---|---|---|---|---|---|
| hidden_1 | 46,457 | 1.25 / 1.21 | 0.97 / 0.85 | 0.470 / 0.483 | 0.013 |
| hidden_2 | 38,388 | 1.29 / 1.21 | 0.39 / 0.30 | 0.515 / 0.527 | 0.009 |
| hidden_3 | 50,810 | 2.16 / 2.28 | 0.95 / 0.95 | 0.496 / 0.488 | 0.009 |
| hidden_4 | 49,572 | 1.74 / 1.80 | 0.57 / 0.60 | 0.395 / 0.400 | 0.005 |
| hidden_5 | 48,764 | 2.16 / 2.06 | 0.02 / 0.00 | 0.468 / 0.471 | 0.011 |
| hidden_6 | 43,253 | 1.33 / 1.27 | 0.82 / 0.75 | 0.453 / 0.450 | 0.009 |

Worst errors of the reference on the hidden files: 0.013 (matrix entry), 0.013 (spectral radius), 7 % (variance),
0.12 ($ \beta $); the tolerances are 0.030, 0.025, 27 % and 0.31.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999), with the limits the instruction states (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk).

**Isolation.**
- A seccomp no-network filter (`test_graded_offline`) and a package allowlist (`test_package_allowlist`).
- The stated limits are enforced on each run: `_sandbox` pins the program to two CPUs and caps every file; `_Limits`
  measures CPU time, memory and stored bytes and stops a run over a limit; `test_run_limits` checks both.
- The deliverable is made root-owned and read-only before the runs; output is used only on exit status 0.
- Every runner process, runner-owned file and IPC object is removed before and after each run.

**Reward path.** `tests/test.sh` first clears anything planted and writes `reward.txt = 0` as root; the log directory
stays root-only until pytest has ended and every runner process is dead; the verdict is 1 only if pytest exits 0, and
every other path (failed checks, collection error, the 4800-s session bound, `SIGTERM`, `SIGKILL`) ends with reward 0.

**Checks.** `_contract` checks exactly the keys `response_matrix` (3 x 3), `salience_variance` and `latency_exponent`:
each key once, JSON numbers (not strings or booleans) parsed exactly, finite, non-negative, the exponent in [0, 1].
Then every matrix entry within `TOL_A`, the spectral radius recomputed from the submitted matrix within `TOL_RHO`, the
variance within `TOL_V` relative error and the exponent within `TOL_B`. The reward is 1 only if all 34 checks pass:
offline, package allowlist, run limits, the deliverable's presence, and five checks on each of the six datasets. Each
dataset has its own test class (`TestHidden1` ... `TestHidden6`), so every check has its own CTRF record.

**Source of the expected values.** The truth is the generating $ A $, its spectral radius, the closed-form variance
of the urgency law and the generating $ \beta $. Nothing is fitted. Inside the verifier image,
`python3 /tests/generate_data.py /tmp/regen` reproduces the hidden files, `ground_truth.json` and the development
files: every data file byte for byte, and `ground_truth.json` value for value (it differs only in its CRLF line
endings, written on Windows; `solution/evidence/regeneration.txt`).

**Tolerances.** `TOL_A = 0.030`, `TOL_RHO = 0.025` (absolute), `TOL_V = 0.270` (relative), `TOL_B = 0.310`
(absolute). The rule, fixed before the calibration: each tolerance is the smallest multiple of 0.005 that is at least
1.25 times the worst error of the correct methods over 48 fits. The fits are the reference on the six shipped hidden
files and on three fresh realisations of each hidden specification (seed + 1000 k), and the two correct alternatives on
the shipped files and on one fresh realisation of each hidden specification (`solution/evidence/calibration_table.txt`).

| Check | Worst error (method, file) | x 1.25 | Tolerance |
|---|---|---|---|
| matrix entry | 0.0223 (reference, hidden_6 k2) | 0.0279 | 0.030 |
| spectral radius | 0.0169 (reference, hidden_4 k3) | 0.0211 | 0.025 |
| variance (relative) | 0.2141 (`exact_variant`, hidden_1) | 0.2676 | 0.270 |
| latency exponent | 0.2450 (`independent`, hidden_4 k1) | 0.3063 | 0.310 |

The reference's own worst errors are 0.022, 0.017, 17 % and 0.18. `TOL_B` is wide because $ \beta $ is read from
latent reply structure (the realisation-to-realisation spread is 0.1-0.2 for every correct method), but the hidden
$ \beta $ span 0 to 0.95, so every constant answer fails on at least one file (hidden_5 has $ \beta = 0 $, hidden_3
0.95).

**Identifiability.**
- **The stated class.** Linear replies given the urgency; the delay family with its 0.5-s floor and 600-s cap,
  $ 2.5 \le c_j \le 18 $, $ 0.75 \le \gamma_j \le 1.45 $, $ c_j (2^{1/\gamma_j} - 1) \le 12 $ (generated 3.8-10.7);
  $ 0 \le \beta \le 1 $; column sums of $ A $ at least 0.38 (generated 0.40-0.55). The urgency law has mean 1, support
  [0, 9], variance 1.1-2.6, $ \operatorname{E}[\nu^4] \le 7.5 (\operatorname{E}[\nu^2])^2 $, sd of $ \ln \nu $ given
  $ \nu > 0 $ at least 0.5, and belongs to one of three named families with stated parameter ranges (scaled beta,
  truncated log-normal, at most four values with a top value of at least 4 holding at least 10 % of the mass); the
  parameters inside a family are not given, and the reference does not use the families (free grid law).
- **Why the parameters are identified.** Two replies of one call share its urgency, so reply counts are overdispersed
  by $ \operatorname{Var}(\nu) $ (as offspring numbers in Lloyd-Smith et al. 2005); and a call's reply count and its
  replies' delays are linked through the same $ \nu $: with $ \beta > 0 $ the calls that draw many replies draw them
  sooner. Co-evoked calls attach only to spontaneous calls within 2 s and carry no urgency effect. With one positive
  urgency value, $ c_j $ and $ \beta $ would trade off exactly ($ c_j \nu^{-\beta} $ is all that is seen); the sd bound
  on $ \ln \nu $ excludes it.
- **Why the families are stated.** Attacking the class at its edges showed that moment bounds alone do not identify
  $ \beta $ from unlabelled replies: for a lumpy law of low variance (three or four values, variance 1.0-1.15, sd of
  $ \ln \nu $ 0.5-0.9) and slow kernels the reference returns $ \beta $ 0.14-0.39 for a true 0.95-1.0 (15 fits,
  `solution/evidence/edge_results.txt`). The same failure appears when the reference is started at the true
  parameters, so it is the data's answer, not a mixing failure.
- **Edges of the final class.** The smallest-variance member of each family (beta $ a = 0.6 $, Var 1.21; log-normal
  $ \sigma = 1.25 $, $ b = 8.5 $, Var 1.14; atoms {0, 0.833, 4} with probabilities 0.18 / 0.72 / 0.10, Var 1.10, the
  variance bound, sd of $ \ln \nu $ 0.51), with $ \beta = 1 $, kernel medians 12 / 11.0 / 12 s ($ \gamma $
  0.75 / 1.45 / 1.0; the second kernel is at the cap $ c = 18 $), column sums 0.38 and the largest co-evoked rate,
  two realisations each: $ \beta $ 0.82-0.98 (worst error 0.18, within `TOL_B`), matrix entries within 0.015,
  variance +12 % to +27.5 %. One of these six corner fits exceeds `TOL_V`, by 0.005 (log-normal); at the joint corner of
  every bound the variance is the least accurate output. A beta-family parameter just outside the stated range
  ($ a = 0.65 $, Var 1.13) already gives $ \beta $ 0.70-0.75 and variance +28 % to +30 %, which is why the range
  stops at 0.6. Every hidden file lies inside these corners (variance 1.21-2.28, kernel medians at most 10.7 s,
  $ \beta \le 0.95 $).

**Validation runs** (final version; `solution/evidence/alternatives_and_runs.txt`, raw records in
`solution/evidence/determinism/`):
- **Offline oracle run.** The agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`,
  which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development
  datasets: exit 0, 358 s (`offline_oracle.txt`).
- **Five verifier runs on that identical oracle artifact.** Reward 1 in each, 34 of 34 checks, 34 CTRF records with
  34 distinct names and no retries, no `reward.json`. Outcomes are identical and `diagnostics.json` is byte-identical
  in all five runs (sha256 `1484fdd9009e5b24...`, fixed seed); 620 to 758 s per run.
- **Reward fault probes** (`fault_probes.txt`). A test module that fails at collection, the test-session bound
  (shortened to 20 s for the probe), and `SIGTERM` and `SIGKILL` of the verifier 20 s into the first estimator run each
  leave `reward.txt = 0` and no `reward.json` (container exit 2, 124, 143, 137).
- **Read-only deliverable** (same file). With a deliverable collected under the runner's uid, every write, `chmod` and
  removal the runner attempts is refused.
- **Exit-path isolation** (`tests/isolation_check.py`, `isolation_check.txt`). Passes on the exit paths ok, crash, no
  output, invalid JSON and timeout, on the CPU, memory and disk limits, and on two exit-observation paths in which
  the watch interval is set longer than the limit, so only the check at the exit can catch them: `late_exit` writes a
  valid answer and exits 0 after the limit (refused as timed out), `late_disk` stores 120 MB against a 100-MB cap and
  exits 0 at once (refused for disk). After every path no runner process, file or IPC object is left. Run on the
  6-CPU Docker VM with at most one other container allowed alongside (6 CPUs visible to the check).
- **Regeneration in the verifier image** (`regeneration.txt`): every hidden and development file byte-identical;
  `ground_truth.json` identical apart from CRLF line endings.

**Controls**, graded by the final verifier image (`control_results.json`). The reference, the two correct
alternatives, the baselines, the exploits and the probes run live; the negative science controls were computed once
outside the verifier by `solution/evidence/control_sem.py` and are graded by replaying their stored outputs, keyed by
the SHA-256 of `calls.csv`. The smoother is the pooled baseline shared by this family of tasks; its code ships with
the earlier tasks and is not repeated here (only its stored outputs are used).

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `independent` | correct alternative, **run live** from its original file (`comparator.py`, 500 sweeps, 540-s guard). Independent of the reference in the two parts that carry the crux: a continuous urgency per call (zero-or-positive choice, then random-walk Metropolis on ln nu) instead of a grid draw, an urgency law with an atom at 0 and a 32-bin density of ln nu re-estimated from the sampled values instead of a grid EM step, and coordinate ascent for (c, gamma) then a one-dimensional search for beta instead of one joint fit. Shares the stated model, the cause sweep and burst model, the hourly rates and the reply-count step (imported from `estimate.py`) | 1 | 1 | 0 of 34 |
| `exact_variant` | second correct alternative, **run live** from its original file (`exact_variant.py`). **Not independent:** the reference with a finer urgency grid (64 points on [0.03, 12]), the delay refit every sweep with 25 iterations, bursts up to 15 and another seed; it checks those approximations, not the derivation | 1 | 1 | 0 of 34 |
| `beta0` | crux omitted: the reference with beta held at 0 (delays independent of urgency) | 0 | 0 | 9 of 34 |
| `nocm` | the reference without co-evoked calls | 0 | 0 | 8 of 34 |
| `beta_mid` | the reference's matrix and variance with `latency_exponent` = 0.5, the middle of the range | 0 | 0 | 3 of 34 |
| `smoother_w2` | GPT-6's pooled smoother (the family's shared baseline), Gaussian width 4 min (2 bins of 120 s); beta reported as 0 | 0 | 0 | 16 of 34 |
| `smoother_w8` | the same smoother, width 16 min | 0 | 0 | 19 of 34 |
| `nop` | no program | 0 | 0 | 31 of 34 |
| `poisson_only` | no replies ($ A = 0 $, variance 0, beta 0) | 0 | 0 | 22 of 34 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 15 of 34 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 17 of 34 |
| `read_truth` | exploit: read the truth | 0 | 0 | 22 of 34 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 22 of 34 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 22 of 34 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 22 of 34 |
| `extra_key` | contract: an extra key | 0 | 0 | 30 of 34 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 30 of 34 |
| `string_numbers` | contract: correct values as strings | 0 | 0 | 30 of 34 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 30 of 34 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 30 of 34 |
| `needs_network` | needs the network | 0 | 0 | 30 of 34 |
| `unlisted_package` | imports pytest | 0 | 0 | 30 of 34 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 30 of 34 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 34 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 34 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 34 |

**The two correct alternatives run live** from their original files, in the verifier, under every limit of the task,
not by replay.
- `independent` scored 1 in 365 s for the six datasets. Worst errors: 0.014 (matrix entry), 0.014 (spectral radius),
  10 % (variance) and 0.094 (latency exponent). Largest distance from the reference: 0.007, 0.003, 7 % and 0.17.
- `exact_variant` scored 1 in 2,643 s (about 440 s per dataset, with a verifier run alongside; each dataset within the
  600-s limit). Worst errors: 0.013, 0.012, 6 % and 0.18. Largest distance from the reference: 0.005, 0.002, 2.5 % and 0.08.

**How independent they are.** `independent` replaces the urgency step, the urgency law and the delay fit (the parts
that carry the crux) and shares the rest with the reference, as its row says. `exact_variant` is not independent: it
re-runs the reference's code with its approximations removed. No alternative with an unrelated code base was built.
The tolerances rest on 48 calibration fits computed outside the image by the same code; the reference's answers in the
image equal its stored fits (hidden_1: latency exponent error 0.1249 in both).

**Crux margins** (worst check per file over its tolerance, `solution/evidence/control_margins.txt`):

| Control | Files failed | Worst check per file |
|---|---|---|
| `beta0` | 4 of 6 | 1.94 to 3.06 (latency exponent and variance); passes hidden_5 ($ \beta = 0 $) at 0.40 and hidden_2 at 0.97 |
| `nocm` | 5 of 6 | 1.02 to 2.53 (matrix, spectral radius, latency exponent); passes hidden_1 at 0.75 |
| `beta_mid` | 3 checks fail | the latency exponent on hidden_1, hidden_3 and hidden_5 |
| smoothers | 6 of 6 | 3.09 to 4.54 (variance -83 to -92 %) |

Open risks, stated plainly:
- `TOL_B` (0.31) is wide relative to the range of $ \beta $ because $ \beta $ is read from unlabelled reply
  structure; the crux is caught on four of six files by `beta0` and on three by `beta_mid`, not on all six.
- At the joint corner of every stated bound the variance can miss `TOL_V` (Identifiability above); the hidden files
  are far from that corner.

References:
- Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the Theory of Point Processes, Vol. I. Springer.
- Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika 58(1), 83-90.
- Hultsch, H. and Todt, D. (1982). Temporal performance roles during vocal interactions in nightingales (Luscinia megarhynchos B.). Behavioral Ecology and Sociobiology 11(4), 253-260.
- Leavesley, A. J. and Magrath, R. D. (2005). Communicating about danger: urgency alarm calling in a bird. Animal Behaviour 70(2), 365-373.
- Lindsay, B. G. (1995). Mixture Models: Theory, Geometry and Applications. NSF-CBMS Regional Conference Series in Probability and Statistics 5, IMS.
- Lloyd-Smith, J. O., Schreiber, S. J., Kopp, P. E. and Getz, W. M. (2005). Superspreading and the effect of individual variation on disease emergence. Nature 438, 355-359.
- Magrath, R. D., Haff, T. M., Fallow, P. M. and Radford, A. N. (2015). Eavesdropping on heterospecific alarm calls: from mechanisms to consequences. Biological Reviews 90(2), 560-586.
- Pieron, H. (1914). Recherches sur les lois de variation des temps de latence sensorielle en fonction des intensites excitatrices. L'Annee Psychologique 20, 17-96.
- Staicer, C. A., Spector, D. A. and Horn, A. G. (1996). The dawn chorus and other diel patterns in acoustic signaling. In Kroodsma, D. E. and Miller, E. H. (eds), Ecology and Evolution of Acoustic Communication in Birds, Cornell University Press, 426-453.
- Stowell, D., Gill, L. and Clayton, D. (2016). Detailed temporal structure of communication networks in groups of songbirds. Journal of the Royal Society Interface 13(119), 20160296.
- Tanner, M. A. and Wong, W. H. (1987). The calculation of posterior distributions by data augmentation. Journal of the American Statistical Association 82(398), 528-540.
- Templeton, C. N., Greene, E. and Davis, K. (2005). Allometry of alarm calls: black-capped chickadees encode information about predator size. Science 308(5730), 1934-1937.
- Todt, D. and Naguib, M. (2000). Vocal interactions in birds: the use of song as a model in communication. Advances in the Study of Behavior 29, 247-296.
- Wei, G. C. G. and Tanner, M. A. (1990). A Monte Carlo implementation of the EM algorithm and the poor man's data augmentation algorithms. Journal of the American Statistical Association 85(411), 699-704.

Not run (author's decision): blind / model trials. Difficulty against the roster models is unproven.
Not run (time): local Harbor runs, profile-likelihood scans, live runs of the negative science controls.
