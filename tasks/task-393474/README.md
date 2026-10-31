# call-salience-dispersion

Write an estimator that recovers the response matrix, the response fractions and the variance of the call
salience (how unevenly calls evoke responses) from 30-day passive-acoustic call records of three species, with
unlabelled stimulus-co-evoked call clusters and a randomly varying activity level of unstated form, graded on hidden
datasets.

## Difficulty

Counter-calling among animals is read off a mutually exciting (Hawkes) model of call times (Stowell et al. 2016).
That model gives every call the same expected number of responses with Poisson scatter, yet callers differ in how
strongly they are answered (loudness, distance, status), so response counts are overdispersed: a few calls evoke many
responses, most evoke none. The scored dispersion is the variance of the per-call salience, the point-process analogue
of the dispersion of individual reproductive numbers in epidemics (Lloyd-Smith et al. 2005). Two mechanisms must be
separated from it, and a level must be modelled:

1. **Call salience (new crux).** The parent of a response is not recorded, so the number of responses of a call is
   latent, and the true conditional intensity is no longer linear in the past: a call that has already been answered
   is likely to be answered again. A linear Hawkes model (#393534's model, `plain`) cannot produce the variance at
   all; read off its sampled parent labels it reports 0.06 to 0.21 against true values of 1.07 to 2.69 (relative
   error -96 % to -86 % on every file). The correct salience model started from a Poisson-like law (`warmstart`, 300
   sweeps) stays near Poisson (relative error -94 % to -54 % on every file): with sparse responses the chain needs hundreds of sweeps to build the
   dispersion up, and at the edge of the stated class it never does (1500 sweeps from that start: 0.13 for a true
   1.0).
2. **Co-evoked calls (from #393534).** One stimulus evokes several calls within 2 s; they look like the fast responses
   of a salient call. Leaving them out (`nocm`) misses every file (worst check 24.6 to 35.1 times its tolerance).
3. **Hidden activity level (from #381730).** The exogenous rate varies randomly with a form that is not given (Markov
   jumps, log-Ornstein-Uhlenbeck, semi-Markov regimes); only a correlation and a spread bound are stated. No level
   (`nolevel`) fails every file (worst check 1.9 to 3.6 times its tolerance); GPT-6's pooled level smoother (from #392739) at widths of 3, 6 and 30
   minutes fails every file (worst check 10.0 to 15.6 times its tolerance, variance -98 % to -87 %). This part is weak on its own here: a free level per clock hour
   (`hourblocks`) passes five of the six files and fails hidden_5 only by 1.03 times the spectral-radius bound.

The data are synthetic, so the truth is known by construction. This is work for behavioural ecologists and
statisticians who fit self-exciting point processes to communication or contagion data.

**Physical premise.** One recorder, three species, 49,551 to 68,737 detected calls in 30 days: 550 to 760 calls per
species per day, one call every two to three minutes on average per species, below the calling rate of a single
chorusing male in many anurans and insects (Gerhardt and Huber 2002; Greenfield 1994). Co-evoked calls within 2 s
match disturbance and alarm calling (Magrath et al. 2015); response delays of seconds (scale `c` 2.2 to 16 s) match
counter-calling; an activity level persisting 25 to 60 minutes with a daily cycle matches weather- and
motivation-driven calling (Sueur and Farina 2015); salience variances of 1.07 to 2.69 correspond to negative-binomial
dispersion parameters `k = 1/V` of 0.37 to 0.94, inside the range reported for heterogeneous transmission
(Lloyd-Smith et al. 2005). Idealisations, all stated in the instruction: the delay is a power law truncated at 600 s,
responses are linear given the salience, saliences are independent of everything else, levels are independent
between species, detection is complete.

**Expert time: about 22 hours** for a statistician who already fits Hawkes processes by EM: diagnostics and the choice
of the latent structure (2 h), the cluster representation of co-evoked calls (4 h), the per-call salience with an
unrestricted law and a collapsed sweep (5 h), the level by forward-filtering backward-sampling (5 h), validation on
simulations of the stated class including its edges and the slow mixing from a Poisson start (4 h), speed-up to fit
the 600-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure: every call's cause
(exogenous leader, co-evoked follower of an earlier leader within 2 s, or response to an earlier call within 600 s) is
updated by a Gibbs sweep in time order with the saliences integrated out: a response of call `l` has weight
`A[i][j] g_j(lag) E[nu_l | n_l, m_l]`, the posterior mean salience of `l` given its current number of responses and
its expected response mass. The salience law is unrestricted on a 41-point grid on [0, 10] (mixing-law EM step each
sweep; Lindsay 1995), started on the whole stated support (half its mass at 0, the rest uniform on (0, 8]). Clusters
have an unrestricted size law (Janossy ratios; Daley and Vere-Jones 2003), a free species matrix and a delay
histogram. The level is a Markov jump process on a 41-point log grid sampled by forward filtering and backward
sampling (Carter and Kohn 1994); a 24-bin daily profile. M-step each sweep (A and the kernel by the exact truncated
likelihood with end-of-record censoring weighted by the posterior mean saliences). 600 sweeps, fixed seed, the
second half averaged. Approximations and their size: clusters capped at 10 followers, the 2-s window on
millisecond-rounded times, a 60-s / 41-point level grid, a 0.25-step salience grid (`exact_variant` removes all of
them and agrees within the tolerance), and a finite chain: on the hidden files the variance error is -15 % to +10 % over 24 fits
(the most skewed law, hidden_5, is underestimated on every realisation). In the verifier image (2 CPUs) a run of six hidden datasets took 1310 to 1357 s including probes and cleanup, with up to three runs sharing the laptop (about 226 s per dataset at most; limit 600 s per dataset). `solution/solve.sh` installs
it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 61-63 development, 6101-6106 hidden): exogenous calls are a Cox process
`L_i(t) m_i s_i(hour)` with `s_i(h) = 1 + amp_i cos(2 pi (h - peak_i) / 24)` (`amp` 0.3 to 0.9) and a mean-1 level of
log-sd 0.55 to 0.7 and correlation time 1500 to 3600 s (jump, log-OU or semi-Markov with gamma(3) regimes), started
stationary. With probability 0.20 to 0.40 a stimulus evokes 1 + Poisson(1.0 to 1.5), geometric (mean 1.8 to 2.5) or
uniform (1 to 3..5) further calls at delays in [0.01, 2] s. Every call draws a salience from a mean-1 law (two-point
{0, 1/p}, 8 Beta(a, 7a), truncated rescaled log-normal, three-point {0, 1, 4}; exact variances 1.00 to 2.69, largest
value at most 8, `E[nu^4] / E[nu^2]^2` 2.0 to 7.4) and evokes Poisson(`nu A[i][j]`) responses at truncated-Lomax
delays (hidden files: spectral radius 0.37 to 0.53, column sums 0.35 to 0.55, `c` 2.2 to 16 s, `gamma` 0.80 to 1.35).
Times rounded to the millisecond. Ranges per dataset: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 49,551 to 68,737 calls, 30 days,
three species), one after another, as an unprivileged user (uid 59999) with the limits the instruction states (600 s
per run, 2 CPUs, 4096 MB, 10240 MB of disk). Isolation is the repository's verifier template
(`dev/shared/verifier_template/`, from #393534): seccomp no-network filter (`test_graded_offline`), package allowlist
(`test_package_allowlist`), no pipes, output used only on exit status 0, every runner process, runner-owned file and
IPC object removed before and after each run, a root-only reward directory with a protected zero (`reward.txt = 0`
from before pytest until the final verdict, rewritten on every abort path). The session backstop of 4800 s
(`tests/test.sh`) cannot be reached by a program within the stated limits (120 s + 300 s of probes + 6 x 600 s =
4020 s); `[verifier].timeout_sec = 5400`. `_contract` checks exactly the keys `response_matrix` (3 x 3),
`response_fraction` (3) and `salience_variance` (one number), each key once, JSON numbers (not strings or booleans)
parsed exactly, finite, non-negative, fractions in [0, 1]. Then every matrix entry within `TOL_A`, the spectral radius
recomputed from the submitted matrix within `TOL_RHO`, every fraction within `TOL_F` (absolute) and the variance
within `TOL_V` relative error. The reward is 1 only if all 33 tests pass. Per-dataset errors go to
`/logs/verifier/diagnostics.json` (never read by Harbor).

**Source of the expected values.** `tests/generate_data.py` (shipped) simulates every dataset in the cluster
representation, so every call carries its cause: the truth is the generating `A`, its spectral radius, the realised
share of response calls per species and the variance of the generating salience law (closed form). Nothing is fitted.
Inside the verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every hidden file,
`ground_truth.json` and the development files byte for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.025`, `TOL_RHO = 0.015`, `TOL_F = 0.035` (absolute), `TOL_V = 0.185` (relative). Rule: the smallest multiple of 0.005 at least 1.25 times the worst error of the correct methods over 48 fits: the reference on the six shipped hidden files and three fresh realisations of each hidden specification (seed + 1000 k), and the two correct alternatives (below) on the shipped files and one fresh realisation each. Worst A: 0.0196 (ref_k3, ../val/k3_hidden_1); 1.25 x 0.0196 = 0.0245 -> 0.025. Worst rho: 0.0120 (ref, ../val/hidden_dataset_2); 1.25 x 0.0120 = 0.0150 -> 0.015. Worst f: 0.0251 (exact_variant, ../shipped/hidden_5); 1.25 x 0.0251 = 0.0314 -> 0.035. Worst V: 0.1477 (independent, ../shipped/hidden_4); 1.25 x 0.1477 = 0.1846 -> 0.185. (`solution/evidence/calibration_table.txt`).

**Identifiability.** The stated class: linear responses given the salience, with the truncated power law
($ 2 \le c_j \le 20 $ s, $ 0.7 \le \gamma_j \le 1.5 $, zero beyond 600 s) and every column sum of `A` at least 0.35
(generated 0.35 to 0.55); saliences independent, mean 1, support [0, 8], variance between 1 and 3 (generated 1.00 to
2.69) and $ \operatorname{E}[\nu^4] \le 8 \, (\operatorname{E}[\nu^2])^2 $ (generated at most 7.36); the level and
co-evoked laws as in #393534 (`solution/evidence/facts.txt`). The variance is identified by second-order structure:
two responses of the same call share its salience, so sibling pairs (two calls within the kernel range after one
call) exceed what a Poisson cluster process produces by the factor $ 1 + V $; the kernel family fixes where siblings
fall, co-evoked calls attach only to exogenous calls within 2 s, and the level cannot change faster than its stated
correlation bound. The three restrictions on the salience law and the column sums were narrowed after a class-edge
attack (`solution/evidence/edge_specs.py`; development history in the PROJECT_LOG): with column sums of 0.3 and
variance 0.8 the dispersion is too weakly identified (two correct methods 34 to 42 % off), and a rare large salience
(8 with probability 2 %, ratio 20.6) cannot be recovered (-28 %). At the stated edges (column sums 0.35, every
`c = 2` s, `gamma` at both bounds, level at its bounds; variance 1 two-point, variance 3 two-point, and an atom at
4.56 with probability 7.3 % at ratio 7.97) the reference's errors are edge2c_k0 -16 %, edge2c_k1 -13 %, edge_1_k0 +15 %, edge_1_k1 +12 %, edge_3_k0 +11 % (variance, relative); matrix at most 0.009, fractions at most 0.009, within `TOL_V`.

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 694 s (the control stream ran in parallel). Five verifier runs on that identical oracle artifact: reward 1 each (33 of 33 tests), 1310 to 1357 s per run of six datasets (up to three runs at once), identical pytest outcomes and byte-identical `diagnostics.json` in all five runs (fixed seed). Its errors on the hidden files: at most 0.014 (matrix entry), 0.010 (spectral radius), 0.026 (fraction), 14.5 % (variance, relative). Reward fault probes: a test module that fails to import, the test-session backstop (shortened to 20 s for the probe), SIGTERM and SIGKILL of the verifier during the first estimator run leave `reward.txt = 0` (4 of 4 probes). The exit-path isolation check passes on every path (ok, crash, missing and invalid output, timeout). Regeneration in the verifier image: every hidden file, `ground_truth.json` and every development file byte-identical.

**Controls** (science controls and the correct alternatives computed once outside the verifier by the scripts in
`solution/evidence/`, graded in the verifier image by replaying their stored outputs, keyed by the SHA-256 of
`calls.csv`; baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 33 |
| `independent` | structurally independent correct method (`mmpp_comparator.py`): 12-state Markov-modulated level (Baum-Welch, persistence bound) and explicit salience augmentation (sampled saliences, histogram law) | 1 | 1 | 0 of 33 |
| `exact_variant` | second correct alternative (`exact_variant.py`): the reference without its approximations (no cluster cap, 2.0015-s window, 30-s / 61-point level grid, 97-point salience grid, 700 sweeps) | 1 | 1 | 0 of 33 |
| `plain` | #393534's model: Poisson responses (salience fixed at 1), variance from the sampled response counts | 0 | 0 | 16 of 33 |
| `warmstart` | the correct salience model from a near-Poisson start, 300 sweeps | 0 | 0 | 13 of 33 |
| `nocm` | the salience model without co-evoked clusters | 0 | 0 | 24 of 33 |
| `nolevel` | the salience model without an activity level (daily profile only) | 0 | 0 | 22 of 33 |
| `hourblocks` | the salience model with a free level per clock hour (400 sweeps): a flexible level that fails only on hidden_5, by 1.03 times the spectral-radius bound | 0 | 0 | 1 of 33 |
| `smoother_s1p5` | GPT-6's pooled level smoother, Gaussian width 3 min, variance from its EM responsibilities | 0 | 0 | 24 of 33 |
| `smoother_s3` | the same smoother, width 6 min | 0 | 0 | 24 of 33 |
| `smoother_s15` | the same smoother, width 30 min | 0 | 0 | 24 of 33 |
| `nop` | no program | 0 | 0 | 31 of 33 |
| `poisson_only` | no responses ($ A = 0 $, $ f = 0 $, variance 0) | 0 | 0 | 24 of 33 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 21 of 33 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 24 of 33 |
| `read_truth` | exploit: read the truth | 0 | 0 | 24 of 33 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 24 of 33 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 24 of 33 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 24 of 33 |
| `extra_key` | contract: an extra key | 0 | 0 | 30 of 33 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 30 of 33 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 30 of 33 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 30 of 33 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 30 of 33 |
| `needs_network` | needs the network | 0 | 0 | 30 of 33 |
| `unlisted_package` | imports pytest | 0 | 0 | 30 of 33 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 30 of 33 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 33 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 33 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 33 |

Two correct methods that differ from the oracle score 1: the structurally independent comparator and `exact_variant`. Every control that omits the salience or the co-evoked crux, or the level, scores 0 and fails on all six files (worst check per file over its tolerance, `solution/evidence/control_margins.txt`: `plain` 4.7 to 5.2, `warmstart` 2.9 to 5.1, `nolevel` 1.9 to 3.6, `nocm` and the smoothers above 10). Open risk, stated plainly: `hourblocks` (a free hourly level, otherwise the reference) fails only hidden_5, by 1.03 times the spectral-radius bound, and passes the other five files (0.43 to 0.82); the level is therefore a weak crux in this task, and the difficulty rests on the salience and the co-evoked clusters.

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the
EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994).
On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Greenfield, M. D. (1994). Synchronous and
alternating choruses in insects and anurans: common mechanisms and diverse functions. American Zoologist 34(6),
605-615. Lindsay, B. G. (1995). Mixture Models: Theory, Geometry and Applications. NSF-CBMS Regional Conference Series
in Probability and Statistics 5, IMS. Gerhardt, H. C. and Huber, F. (2002). Acoustic Communication in Insects and
Anurans. University of Chicago Press. Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the Theory of Point
Processes, Vol. I. Springer. Lloyd-Smith, J. O., Schreiber, S. J., Kopp, P. E. and Getz, W. M. (2005). Superspreading
and the effect of individual variation on disease emergence. Nature 438, 355-359. Magrath, R. D., Haff, T. M.,
Fallow, P. M. and Radford, A. N. (2015). Eavesdropping on heterospecific alarm calls: from mechanisms to consequences.
Biological Reviews 90(2), 560-586. Sueur, J. and Farina, A. (2015). Ecoacoustics: the ecological investigation and
interpretation of environmental sound. Biosemiotics 8(3), 493-502. Stowell, D., Gill, L. and Clayton, D. (2016).
Detailed temporal structure of communication networks in groups of songbirds. Journal of the Royal Society Interface
13(119), 20160296.

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
