# post-alarm-silence

Write an estimator that recovers the response matrix and the response fractions of counter-calling among three
bird species from 30-day passive-acoustic call records, separating vocal responses from unlabelled alarm-call
clusters, from the post-alarm silence that each latent disturbance imposes on all other calling for up to 600 s,
and from a randomly varying activity level of unstated form, graded on hidden datasets.

## Difficulty

How much of a community's calling is a response to other calls rather than driven from outside is read off a
mutually exciting (Hawkes) model of call times (Stowell et al. 2016): its response matrix and spectral radius
measure how strongly calls propagate. Predators shape that record twice. A passing raptor evokes a burst of
alarm calls within seconds (Magrath et al. 2015), and then the community falls silent for minutes: anti-predator
silence and chorus shutdown are documented in birds and anurans (Tuttle and Ryan 1982; Lima and Dill 1990). The
three mechanisms of the record:

1. **Post-alarm silence on latent disturbances (new crux, inhibitory).** After every disturbance (an exogenous
   call that evoked alarm calls) the intensity of every non-alarm call, exogenous calls AND responses of all
   species, is multiplied by an unstated recovery function `psi(u)` for 600 s; overlapping disturbances multiply.
   Every method of this family is excitatory: a Hawkes intensity cannot drop below its background, so the silence
   is read as weak responses. #393534's own reference (alarm clusters and level exact, no silence) misses every
   file by 0.10 to 0.22 on a matrix entry (spectral radius -0.16 to -0.29). The silence also multiplies the responses, so the response matrix's exposure is
   `sum_l integral Phi(t_l + s) g(s) ds`, not the kernel mass: silencing only the exogenous calls (`exoonly`)
   misses by 0.08 to 0.21 (spectral radius -0.12 to -0.28). Which exogenous calls are disturbances is latent; taking every observed fast group as one
   (`heur`) finds about 1.5 times too many, dilutes `psi` and misses by 0.065 to 0.17
   (spectral radius -0.05 to -0.19). A signed-kernel (mean-field) Hawkes
   cannot separate a response kernel from a silence that follows only the disturbances. The correct treatment
   makes the silence factor a function of the latent cluster labels: a leader that gains its first alarm call
   silences the next 600 s, which changes the likelihood of every call there.
2. **Alarm clusters (from #393534).** Alarm calls within 2 s of the exogenous call look like the fastest
   responses; a Hawkes fit without them (`plain`) is off by 0.12 to 0.39 in the fractions (its matrix errors partly cancel
   with the silence: clusters inflate `A`, silence deflates it, which is why the fractions are scored too).
3. **Hidden persistent activity level (from #381730).** Form not given and different between datasets; leaving it
   out (`nolevel`) misses five of the six files (0.89 to 2.0 times the tolerance, worst check per file: this crux is
   the weaker one); GPT-6's pooled level smoother, which has no cluster or silence term, misses at all three widths
   tried (2, 6, 30 min) by 3.3 to 11.3 times the tolerance, mostly in the fractions (0.12 to 0.40).

Every flawed fit converges to a plausible answer without a warning sign: a fitted excitatory model simulated by
the agent reproduces call counts and fast clustering, and the silence only shows as a slightly lower background.
The data are synthetic, so the truth is known by construction. This is work for behavioural ecologists and
statisticians who fit self-exciting point processes to animal communication data.

**Physical premise.** One recorder, three bird species, 23,810 to 33,229 detected calls in 30 days (250-450 per species per
day, below the calling rate of one singing territorial male). Alarm calls within 2 s of the disturbing call match
heterospecific alarm calling; silence of minutes after an alarm matches the reduced singing after predator
exposure (`psi(0+)` 0.05-0.35, recovery within 2-6 min, all calling resumed by 600 s); counter-calling delays of
seconds (`c` 2.2-16 s) and an activity level persisting 25-60 min with a daily cycle (Sueur and Farina 2015).
Idealisations, all stated in the instruction: the response delay is a power law truncated at 600 s, every call
evokes responses by the same linear rule, the silence multiplies all non-alarm calling of the three species
alike, the levels are independent between species, and detection is complete.

**Expert time: about 20 hours** for a statistician who fits Hawkes processes by EM: diagnostics and the choice of
the latent structure (2 h), the cluster representation with an unrestricted alarm law (3 h), the silence as a
label-dependent factor (likelihood change of a disturbance switch, exposure of the response matrix, monotone
recovery; 6 h), the stochastic EM with forward-filtering backward-sampling of the level (5 h), validation on
simulations of the stated class including its edges (3 h), speed-up to the 600-s limit (1 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the exact latent structure: every call's
cause (exogenous leader, alarm follower of an earlier leader within 2 s, or response to an earlier call within
600 s) is updated by a Gibbs sweep in time order. Clusters have an unrestricted size law (`p_n`, `n = 0..10`,
Janossy ratios `(n + 1) p_{n+1} / p_n`; Daley and Vere-Jones 2003), a free follower-species matrix and a delay
histogram. When a leader gains its first follower it becomes a disturbance; the weight of that move includes the
silence it imposes: `prod psi` over the non-alarm calls of the next 600 s times `exp(-integral lambda Phi (psi - 1))`
(intensity on a 2-s grid). `psi` is a free non-decreasing step function on 17 bins (multiplicative score step,
then isotonic regression). The level is a Markov jump process on a 41-point log grid sampled by forward filtering
and backward sampling (Carter and Kohn 1994) with the silenced exposure. M-step every sweep; `A` and `(c, gamma)`
by the exact likelihood given the labels with exposure `sum_l integral Phi(t_l + s) g(s) ds` (Phi at the
midpoints of 25 lag bins). The sampler starts with the fast groups formed (it removes false followers; from an
all-exogenous start it converges far more slowly: PROJECT_LOG). 300 sweeps, fixed seed, second half averaged.
Approximations and their size: clusters capped at 10 followers, the 2-s window on millisecond-rounded times,
`psi` on 17 bins, Phi on a 2-s grid and at 25 lag-bin midpoints, the level on a 60-s, 41-point grid;
`exact_variant` removes them and agrees within the tolerances. 194 to 239 s per hidden file on this laptop with four fits at
once; in the verifier image the six hidden files took 535 s together (about 90 s each, run 5 alone; limit 600 s
per file). `solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 51-53 development, 5101-5106 hidden): three species, 30 continuous
days. Exogenous calls: `L_i(t) m_i s_i(hour) Phi(t)`, `s_i(h) = 1 + amp_i cos(2 pi (h - peak_i) / 24)` (`amp`
0.3-0.9), mean-1 level of log-sd 0.55-0.7 and correlation time 1500-3600 s (jump, log-OU, semi-Markov). With
probability 0.20-0.30 a stimulus evokes 1 + Poisson(1.0-1.5), geometric (mean 1.8-2.5) or uniform (1..3-5) alarm
calls at delays in [0.01, 2] s; that exogenous call is a disturbance. `psi(u) = 1 - (1 - psi0) r(u)` with
truncated-exponential (scale 100-200 s), ramp (flat to 30-90 s, linear to 200-360 s) or logistic (midpoint
120-240 s) recovery `r`, `psi0` 0.05-0.35. Responses: Poisson(`A[i][j]`) candidates at truncated-Lomax delays,
each kept with probability `Phi` at its time (hidden: spectral radius 0.22-0.58, `c` 2.2-16 s, `gamma`
0.42-0.88). Two passes (exogenous calls with clusters in time order, then responses). Times rounded to the
millisecond. Ranges per dataset: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 23,810 to 33,229 calls, 30 days,
three species), one after another, as an unprivileged user (uid 59999) with the limits the instruction states (600 s
per run, 2 CPUs, 4096 MB, 10240 MB of disk). Isolation is the repository's current verifier (from #393448 / #393474
via #393534): seccomp no-network filter (`test_graded_offline`), package allowlist (`test_package_allowlist`), no
pipes, output used only on exit status 0, every runner process, runner-owned file and IPC object removed before and
after each run, a root-only reward directory with a protected zero (`reward.txt = 0` from before pytest until the
final verdict, rewritten on every abort path). The test session has a backstop of 4800 s (`tests/test.sh`) that a
program within the stated limits never reaches (120 s network probe + 300 s package probe + 6 x 600 s = 4020 s);
`[verifier].timeout_sec = 5400` lies above it. `_contract` checks exactly the keys `response_matrix` (3 x 3) and
`response_fraction` (3), each key once, JSON numbers (not strings or booleans) parsed exactly, finite,
non-negative, fractions in [0, 1]. Then every matrix entry within `TOL_A`, the spectral radius recomputed from the
submitted matrix within `TOL_RHO` and every fraction within `TOL_F` (absolute); reward 1 only if all 27 checks pass.
Per-dataset values and errors go to `/logs/verifier/diagnostics.json` (never read by Harbor).

**Source of the expected values.** `tests/generate_data.py` (shipped for review) simulates every dataset in the
cluster representation, so every call carries its cause: the truth is the generating $ A $, its spectral radius and
the realised share of response calls per species. Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development
files byte for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.065`, `TOL_RHO = 0.050`, `TOL_F = 0.035`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over 54 fits: the reference on the six shipped hidden
files and on two fresh realisations of each hidden specification (seed + 1000 k), and the three correct
alternatives (below) on the shipped files and one fresh realisation each. Worst errors 0.0484 (matrix entry), 0.0382
(spectral radius), 0.0249 (fraction), all from the AR-level alternative: 1.25 x 0.0484 = 0.0605 -> 0.065,
1.25 x 0.0382 = 0.0478 -> 0.050, 1.25 x 0.0249 = 0.0311 -> 0.035 (`solution/evidence/calibration_table.txt`). The
reference alone: worst 0.034 / 0.022 / 0.017.

**Identifiability.** The stated class: linear responses with the truncated power law of the stated ranges
($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s), modulated by the silence factor; exogenous
calls with a daily shape (largest over smallest within any hour at most 1.8; generated at most 1.703) times an
exogenous level, independent between species, with the same distribution at every time, standard deviation at most
0.9 times its mean (generated at most 0.795) and $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for
$ u \ge 30 $ s (generated margins +0.0015 to +0.017); alarm calls only after an exogenous call, 0.01 to 2 s later,
with probability at most 0.35 per stimulus (generated 0.20 to 0.30) and a law that does not depend on time, level or
silence; a recovery function $ \psi $ that is non-decreasing, in (0, 1], the same for the three species, equal to 1
from 600 s and with deficit $ \int_0^{600} (1 - \psi) \le 240 $ s (generated 79 to 196 s; `facts.txt`). Four
features separate the mechanisms. (i) Outside 2 s only responses, the level and the silence shape the record; the
level cannot decorrelate faster than $ u/1200 $, so it cannot mimic either. (ii) Inside 2 s the stated kernel family
fixes the response mass from its shape beyond 2 s ($ c_j \ge 2 $ s), and alarm calls attach only to exogenous calls.
(iii) The silence follows only disturbances (leaders of a non-empty alarm cluster), while responses follow every
call: the many calls that are not disturbances fix $ A $ and the kernel, and the deficit after the identified
disturbances fixes $ \psi $; a silence that followed every call would be confounded with the response kernel, which
is why only the latent disturbances carry it. (iv) The two stated bounds keep silence from covering the record:
without them $ \psi $ near 0 for 600 s and a disturbance after every exogenous call would leave almost no unsilenced
calls. Class-edge attack (`edge_specs.py`, two specifications, two realisations each: $ \psi = 0.02 $ for 230 s
(deficit 225 s of the 240 allowed) and a linear recovery over the whole 600 s; alarm probability 0.35; every
$ c_j = 2 $ s; $ \gamma $ at both bounds; the least bursty alarm law (1 + Poisson(0.3)) and alarm calls piled at the
end of the window (beta(4, 1)); the level at the correlation and at the spread bound): the reference's worst errors
0.037 / 0.027 / 0.010 (`edge_stress.txt`), inside the tolerances. Attainability on every hidden file: four correct
methods with different level models and numerics land within the tolerances on every fit (Tolerances).

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 291 s. Five verifier runs on that identical oracle artifact: reward 1 each (27 of 27 checks), 556 to 813 s per run of six datasets (runs 1 to 4 two at a time next to the control streams, run 5 alone), identical pytest outcomes and byte-identical `diagnostics.json` (sha256 8fe2a3b5...; the reference uses a fixed seed). Its errors on the hidden files in the image: at most 0.029 (matrix entry), 0.019 (spectral radius), 0.013 (fraction). Reward fault probes: a test module that fails to import, the test-session backstop (shortened to 20 s for the probe), SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok, crash, missing and invalid output, timeout); regeneration in the image is byte-identical.

**Controls** (science controls and the three correct alternatives computed once outside the verifier by the scripts
in `solution/evidence/` through `run_queue.py`, graded in the verifier image by replaying their stored outputs,
keyed by the SHA-256 of `calls.csv`; baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 27 |
| `independent` | structurally independent correct method (`mmpp_comparator.py`): 12-state Markov-modulated level, free values and transitions (Baum-Welch, persistence bound), sampled level path | 1 | 1 | 0 of 27 |
| `ar_level` | second correct alternative (`ar_level_variant.py`): log-AR(1) level, full-grid FFBS | 1 | 1 | 0 of 27 |
| `exact_variant` | third correct alternative (`exact_variant.py`): the reference without its approximations | 1 | 1 | 0 of 27 |
| `plain` | #381730's method: Hawkes + hidden Markov-jump level, no alarm clusters, no silence | 0 | 0 | 13 of 27 |
| `v393534` | #393534's reference unchanged: alarm clusters and level exact, no silence | 0 | 0 | 18 of 27 |
| `heur` | silence on observed fast groups (a call with another call within 2 s after it and none in the 2 s before) | 0 | 0 | 17 of 27 |
| `exoonly` | latent disturbances, but the silence multiplies only the exogenous calls (responses not silenced) | 0 | 0 | 15 of 27 |
| `nolevel` | exact alarm and silence treatment, no activity level (daily profile only) | 0 | 0 | 9 of 27 |
| `smoother_s1` | GPT-6's pooled level smoother, Gaussian width 2 min | 0 | 0 | 13 of 27 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 13 of 27 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 13 of 27 |
| `nop` | no program | 0 | 0 | 25 of 27 |
| `poisson_only` | no responses ($ A = 0 $, $ f = 0 $) | 0 | 0 | 18 of 27 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 14 of 27 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 16 of 27 |
| `read_truth` | exploit: read the truth | 0 | 0 | 18 of 27 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 18 of 27 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 18 of 27 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 18 of 27 |
| `extra_key` | contract: an extra key | 0 | 0 | 24 of 27 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 24 of 27 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 24 of 27 |
| `negative_zero` | contract: one entry written as `-1e-324` | 0 | 0 | 24 of 27 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 24 of 27 |
| `needs_network` | needs the network | 0 | 0 | 24 of 27 |
| `unlisted_package` | imports pytest | 0 | 0 | 24 of 27 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 24 of 27 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 27 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 27 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 27 |

Three correct methods that differ from the oracle score 1: the structurally independent comparator and two correct
alternatives (`ar_level`, a different level model; `exact_variant`, the reference without its approximations).
Every control that omits the silence or the alarm clusters fails on all six files (worst-check-to-tolerance ratios
per file in `control_margins.txt`: `plain` 3.5 to 11.2, `v393534` 3.3 to 5.8, `exoonly` 2.3 to 5.6, `heur` 1.13 to
3.7, smoothers 3.3 to 11.3). `nolevel` fails five of the six files (1.57 to 2.01) and passes `hidden_6` (0.89),
so it scores 0; the level crux is the weaker one, as in #393534.

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Tuttle, M. D. and Ryan, M. J. (1982). The role of synchronized calling, ambient light, and ambient
noise, in anti-bat-predator behavior of a treefrog. Behavioral Ecology and Sociobiology 11(2), 125-131. Celeux, G.
and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the
mixture problem. Computational Statistics Quarterly 2, 73-82. Lima, S. L. and Dill, L. M. (1990). Behavioral
decisions made under the risk of predation: a review and prospectus. Canadian Journal of Zoology 68(4), 619-640.
Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Daley, D. J.
and Vere-Jones, D. (2003). An Introduction to the Theory of Point Processes, Vol. I. Springer. Magrath, R. D.,
Haff, T. M., Fallow, P. M. and Radford, A. N. (2015). Eavesdropping on heterospecific alarm calls: from mechanisms to
consequences. Biological Reviews 90(2), 560-586. Sueur, J. and Farina, A. (2015). Ecoacoustics: the ecological
investigation and interpretation of environmental sound. Biosemiotics 8(3), 493-502. Stowell, D., Gill, L. and
Clayton, D. (2016). Detailed temporal structure of communication networks in groups of songbirds. Journal of the
Royal Society Interface 13(119), 20160296.

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
