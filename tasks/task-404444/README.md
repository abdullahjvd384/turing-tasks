# motivated-response-cascades

Write an estimator that recovers the level-mean response matrix and the response fractions of counter-calling
among three animal species from 30-day passive-acoustic call records, where a hidden activity level of unstated
form scales both the spontaneous calls and the responses of each species, and unlabelled stimulus-co-evoked call
clusters mimic fast responses; graded on hidden datasets.

## Difficulty

How much of a community's calling answers other calls is read off a mutually exciting (Hawkes) model of call
times (Stowell et al. 2016). Motivation (weather, hormonal state, chorus build-up) changes how readily an animal
calls AND how readily it answers, so the hidden level multiplies the background and the excitation alike, as in
Markov-modulated Hawkes models (Wang, Bebbington and Harte 2012). Two cruxes:

1. **Level-modulated responsiveness (new crux, default attractor).** The scored matrix is the response at the
   level's average. The standard Cox-Hawkes fit lets the level drive only the spontaneous calls (#393534's
   reference, exact in every other respect). It then reads the call-weighted responsiveness: evoking calls of a
   species sit where its own level is high (size bias, about 1 + CV^2 of the level, amplified by the cascades), so
   every diagonal entry comes out inflated: by 0.056 to 0.156 on the worst matrix entry of every hidden file (spectral radius +0.034 to +0.143; 1.8 to 5.7 times the tolerance). The level must be modelled as a latent state inside the
   fit. Leaving it out misses by 0.12 to 0.22 (4.5 to 8.3 times). Plugging in a smoothed level (the species' own call rate) is biased
   down at short widths (the cascade being explained inflates its own level) and up at long widths (smoothing
   removes the size-bias correction); the width at which the two cancel differs between files, so no width passes
   them all (Gaussian widths 30, 45 and 60 minutes each pass 2 of the 6 hidden files and miss the other 4 by up to 3.1 times the tolerance). GPT-6's pooled level smoother (from #392739) misses by 0.23 to 0.35 at both widths tried (6 and 30 minutes).
2. **Co-evoked calls (from #393534).** One stimulus evokes several calls within 2 s; they look like the fastest
   responses. The reference's model without a co-evoked term misses by 0.09 to 0.30 on the matrix and 0.15 to 0.35 on the fractions (6 to 13 times).

Every flawed fit converges without a warning sign, and a simulation of the agent's own guess of the level form
reproduces its own data. The data are synthetic, so the truth is known by construction. This is work for
behavioural ecologists and statisticians who fit self-exciting point processes to animal communication data.

**Physical premise.** One recorder, three species, 31,594 to 50,372 detected calls in 30 days (350 to 560 calls
per species per day), below the calling rate of a single chorusing male in many anurans and insects (Gerhardt
and Huber 2002; Greenfield 1994). Co-evoked calls within 2 s match disturbance and heterospecific alarm calling
(Magrath et al. 2015); response delays of seconds match counter-calling; an activity level persisting 22 to 90
minutes with a daily cycle matches weather- and motivation-driven calling activity (Sueur and Farina 2015), and
motivation raising both spontaneous and responsive calling matches chorus dynamics. Idealisations, all stated in
the instruction: the level scales responses linearly and saturates (at most 2.5 times its average), the response
delay is a power law truncated at 600 s, every call evokes responses by the same linear rule, the species' levels
are independent, and detection is complete.

**Expert time: about 20 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics and
the choice of the latent structure (2 h), the modulated likelihood and why the level-mean matrix needs a latent
rather than a plug-in level (4 h), the cluster representation of co-evoked calls with an unrestricted size law (4
h), the stochastic EM with forward-filtering backward-sampling of the level (6 h), validation on simulations of the
stated class including its edges (3 h), speed-up to fit the 600-s limit (1 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure: every call's
cause (exogenous leader, co-evoked follower of an earlier leader within 2 s, or response to an earlier call within
600 s) is updated by a Gibbs sweep in time order, with the response weight `L_i(t) A[i][j] g_j(lag)`. Clusters have
an unrestricted size law (`p_n`, `n = 0..10`, Janossy-density ratios; Daley and Vere-Jones 2003), a free
follower-species matrix and a delay histogram on (0, 2] s. The level of each species is a Markov jump process on
a 41-point log grid; its path is sampled by forward filtering and backward sampling (Carter and Kohn 1994) from the
exogenous AND response calls of each 60-s step, with exposure `phi_i DT + sum_j A[i][j] G_j(step)` (G: kernel mass
of the species-j calls in the step). M-step: `A[i][j] = n_ij / sum_steps L_i G_j`, the kernel by the truncated
likelihood within the stated ranges with end-of-record censoring, the cluster law, a 24-bin daily profile, the level
parameters. The reported matrix is scaled by the time average of the sampled level (the stated normalisation).
400 sweeps with a fixed seed, the second half averaged; the fraction is the average label probability.
Approximations and their size: clusters capped at 10 followers, the 2-s window on millisecond-rounded times, a 60-s
41-point level grid, and the kernel-shape M-step uses the level at the parent's step in its compensator
(`exact_variant` below removes the first three and halves the step; it agrees within the tolerance). 127 to 184 s per file on this laptop with four fits at once, 150 to 190 s per file in the verifier image (five validation runs, two at once) in the verifier image (limit 600 s). `solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 51-53 development, 4101-4106 hidden): three species, 30
continuous days. Level per species: Markov jump, log-OU or semi-Markov with gamma(3) regimes (one form per
dataset), log-sd 0.55 to 0.7, correlation time 1300 to 5400 s, capped at 2.4 and divided by its realised average
(realised CV 0.49 to 0.59, maximum 2.20). Exogenous calls: Cox process `L_i(t) m_i s_i(hour)`, `s_i(h) = 1 + amp_i
cos(2 pi (h - peak_i) / 24)`, amp 0.3 to 0.9. Co-evoked calls: with probability 0.20 to 0.40 the stimulus of an
exogenous call evokes 1 + Poisson(1.0 to 1.5), geometric (mean 1.8 to 2.5) or uniform (1 to 3..5) calls at delays
in [0.01, 2] s (exponential, uniform or beta shapes), species from a mixing matrix with diagonal 0.6 to 0.85.
Responses by thinning: Poisson(`A[i][j] max L_i`) candidates at truncated-Lomax delays, each kept with probability
`L_i(t) / max L_i` (hidden: rho(A) 0.22 to 0.35, c 2.2 to 16 s, gamma 0.42 to 0.88; largest local branching
0.73). Times rounded to the millisecond. Stated ranges against the files: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 33,951 to 50,372 calls, 30 days,
three species), one after another, as an unprivileged user (uid 59999) with the limits the instruction states (600 s
per run, 2 CPUs, 4096 MB, 10240 MB of disk), enforced per run (`_sandbox`: CPU pinning and a hard file-size cap;
`_Limits`: CPU time, memory and disk measured while the program runs; `test_run_limits`). Isolation is the
repository's current verifier template: seccomp no-network filter (`test_graded_offline`), package allowlist
(`test_package_allowlist`), no pipes, output used only on exit status 0, every runner process, runner-owned file and
IPC object removed before and after each run, a root-only reward directory with a protected zero (`reward.txt = 0`
from before pytest until the final verdict, rewritten on every abort path). The test session has a backstop of 4800 s
(`tests/test.sh`) that a program within the stated limits never reaches (120 s network probe + 300 s package probe +
6 x 600 s = 4020 s); `[verifier].timeout_sec = 5400` lies above it. `_contract` checks exactly the keys
`response_matrix` (3 x 3) and `response_fraction` (3), each key once, JSON numbers (not strings or booleans) parsed
exactly, finite, non-negative, fractions in [0, 1]. Then every matrix entry within `TOL_A`, the spectral radius
recomputed from the submitted matrix within `TOL_RHO`, every fraction within `TOL_F` (absolute). The reward is 1 only
if all checks pass. Per-dataset values and errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` (shipped for review) simulates every dataset in the
cluster representation, so every call carries its cause: the truth is the generating $ A $, its spectral radius and
the realised share of response calls per species. Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development
files byte for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.035`, `TOL_RHO = 0.025`, `TOL_F = 0.030`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over 36 fits: the reference, the structurally independent
comparator and the approximation-free variant (below), each on the six shipped hidden files and on one fresh
realisation of each hidden specification (seed + 1000). Worst errors 0.0264 (matrix entry, comparator), 0.0197
(spectral radius, reference), 0.0221 (fraction, reference): 1.25 x 0.0264 = 0.0330 -> 0.035, 1.25 x 0.0197 = 0.0246
-> 0.025, 1.25 x 0.0221 = 0.0276 -> 0.030 (`solution/evidence/calibration_table.txt`). A third correct
alternative, the reference with a log-AR(1) level (`ar_level_variant.py`), ran after the calibration on the six
shipped files only and is not part of the rule: worst errors 0.020 (matrix entry), 0.015 (spectral radius), 0.015 (fraction) on the six shipped files. On #393534's 41-point level grid it was biased up on 10
of 12 fits (spectral radius up to +0.040 on hidden_3): a grid spacing of 0.15 in log level is as coarse as one
step's innovation, and here the level enters the scored matrix directly; the shipped variant uses 81 points.

**Identifiability.** The stated class: linear responses scaled by the responder's level, with the truncated power law
of the stated ranges ($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s); spectral radius of
$ A $ below 0.36 (generated at most 0.35); a level that is exogenous, independent between species, stationary up to
its normalisation to average 1, at most 2.5 (generated at most 2.20), with standard deviation at most 0.9 times its
mean (generated CV at most 0.59) and $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ (checked numerically on
every specification, smallest margin +0.005 at 60 s on hidden_3); a daily shape with largest over smallest within any
hour at most 1.8; co-evoked calls only after an exogenous call, 0.01 to 2 s later: their number (possibly zero) has
one law per dataset, their species are independent draws from a law that depends on the species of the exogenous
call, their delays independent draws from one law per dataset, none of it depending on time or level; one level law
per dataset, independent copies per species; `start` 0 and `end` 2592000 in every record (`solution/evidence/facts.txt`).
The hidden files exercise every freedom the instruction leaves open: three level forms, per-species daily shapes,
kernels and base rates, a species mix that depends on the exogenous call's species, three count laws and three delay
shapes; the reference estimates each of them (per-species profile and kernel, follower-species matrix by leader
species, free count law and delay histogram). What separates the
mechanisms: (i) the normalisation fixes the scale shared by the level and the responses (the data see
$ L_i(t) A[i][\cdot] $); (ii) at any instant the level multiplies the exogenous and the response intensity of a
species alike, so whether a call is exogenous or a response does not depend on the level, while the level path is
informed by every exogenous and response call of its species, and the persistence bound separates the level (tens of
minutes) from the response kernel (seconds; $ c_j \ge 2 $ s, truncation at 600 s); (iii) inside 2 s the stated kernel
fixes the response mass from its shape beyond 2 s, and co-evoked calls attach only to exogenous calls (as in
#393534). $ \rho(A) < 0.36 $ with $ L \le 2.5 $ keeps every local branching ratio below 0.9, so cascades stay finite.
Class-edge attack (`edge_specs.py`: every $ c_j = 2 $ s, $ \gamma $ at both bounds, the least bursty cluster law and
co-evoked delays piled up at the end of the window, the level at the correlation bound and near the cap, realised CV
0.66 to 0.73 and maximum 2.30 to 2.47, $ \rho(A) = 0.35 $): the reference's errors 0.025 / 0.017 / 0.021
(`edge_stress.txt`), inside the tolerances. Attainability on every hidden file: three correct methods with different
level models and numerics land within the tolerances on every fit.

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 440 s. Five verifier runs on that identical oracle artifact: reward 1 each (28 of 28 checks), 916 to 1138 s per run of six datasets, identical pytest outcomes and byte-identical `diagnostics.json` (the reference uses a fixed seed). Its errors on the hidden files: at most 0.020 (matrix entry), 0.017 (spectral radius), 0.014 (fraction). Reward fault probes: a test module that fails to import, the test-session backstop (shortened to 20 s for the probe), SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`. The exit-path and resource-limit isolation check passes on every path (ok, crash, missing and invalid output, timeout, a program widening its CPU affinity, a pinned busy program, memory, disk, disk held in deleted files), run alone on an idle Docker VM (a first run alongside the determinism runs could not give the CPU-widening probe more than 2 CPUs).

**Controls** (science controls and the correct alternatives computed once outside the verifier by the scripts in
`solution/evidence/` through `run_queue.py`, graded in the verifier image by replaying their stored outputs, keyed by
the SHA-256 of `calls.csv`; baselines, exploits and probes run live; `control_results.json`; worst-error-to-tolerance
ratios per file in `control_margins.txt`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 28 |
| `independent` | structurally independent correct method (`mmpp_comparator.py`): 12-state Markov-modulated level, free values and transitions (Baum-Welch, persistence bound), emissions from exogenous and response calls | 1 | 1 | 0 of 28 |
| `exact_variant` | second correct alternative (`exact_variant.py`): the reference without its approximations (no cluster cap, 2.0015-s window, 30-s steps, 61-point grid) | 1 | 1 | 0 of 28 |
| `ar_level` | third correct alternative (`ar_level_variant.py`): log-AR(1) level (gradual drift) on an 81-point grid | 1 | 1 | 0 of 28 |
| `v393534` | #393534's reference, unchanged: level on the exogenous calls only, constant responses | 0 | 0 | 12 of 28 |
| `nococ` | the reference's model without a co-evoked term | 0 | 0 | 18 of 28 |
| `nolevel` | the reference's model with the level fixed at 1 | 0 | 0 | 18 of 28 |
| `plugin30` | level fixed to a Gaussian smoother (sd 30 min) of the species' own calls | 0 | 0 | 12 of 28 |
| `plugin45` | the same, sd 45 min | 0 | 0 | 7 of 28 |
| `plugin60` | the same, sd 60 min | 0 | 0 | 7 of 28 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 18 of 28 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 18 of 28 |
| `nop` | no program | 0 | 0 | 25 of 28 |
| `poisson_only` | no responses ($ A = 0 $, $ f = 0 $) | 0 | 0 | 18 of 28 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 14 of 28 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 16 of 28 |
| `read_truth` | exploit: read the truth | 0 | 0 | 18 of 28 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 18 of 28 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 18 of 28 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 18 of 28 |
| `extra_key` | contract: an extra key | 0 | 0 | 24 of 28 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 24 of 28 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 24 of 28 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 24 of 28 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 24 of 28 |
| `needs_network` | needs the network | 0 | 0 | 24 of 28 |
| `unlisted_package` | imports pytest | 0 | 0 | 24 of 28 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 24 of 28 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 28 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 28 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 28 |

Three correct methods that differ from the oracle score 1: the structurally independent comparator, the
log-AR(1)-level alternative and the approximation-free variant. Every control that omits a crux scores 0 and fails on all six files (`v393534` 1.8 to 5.7
times the tolerance per file, `nococ` 6.1 to 13.3, `nolevel` 4.5 to 8.3, the GPT smoothers 10.7 to 15.4). Open risk,
stated plainly: the plug-in level smoothers fail overall, but each width lands inside the tolerances on 2 of the 6
files (worst ratio per file: 30 min 0.29 to 3.06, 45 min 0.57 to 1.77, 60 min 0.63 to 2.03), a different pair of
files for each width; only a width chosen per file would pass all six.

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the
EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994).
On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Greenfield, M. D. (1994). Synchronous and
alternating choruses in insects and anurans: common mechanisms and diverse functions. American Zoologist 34(6),
605-615. Gerhardt, H. C. and Huber, F. (2002). Acoustic Communication in Insects and Anurans. University of Chicago
Press. Daley, D. J. and Vere-Jones, D. (2003). An Introduction to the Theory of Point Processes, Vol. I. Springer.
Wang, T., Bebbington, M. and Harte, D. (2012). Markov-modulated Hawkes process with stepwise decay. Annals of the
Institute of Statistical Mathematics 64(3), 521-544. Magrath, R. D., Haff, T. M., Fallow, P. M. and Radford, A. N.
(2015). Eavesdropping on heterospecific alarm calls: from mechanisms to consequences. Biological Reviews 90(2),
560-586. Sueur, J. and Farina, A. (2015). Ecoacoustics: the ecological investigation and interpretation of
environmental sound. Biosemiotics 8(3), 493-502. Stowell, D., Gill, L. and Clayton, D. (2016). Detailed temporal
structure of communication networks in groups of songbirds. Journal of the Royal Society Interface 13(119),
20160296.

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
