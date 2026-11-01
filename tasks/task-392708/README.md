# storage-selected-cascades

Write an estimator that recovers the response matrix and the response fractions of counter-calling among three
animal species from 30-day call records of a storage-limited recorder that keeps a fixed-length segment only if it
holds a minimum number of calls (overwritten calls still evoke responses), separating vocal responses from
unlabelled co-evoked call clusters and from a randomly varying activity level of unstated form, graded on hidden
datasets.

## Difficulty

How much of a community's calling is a response to other calls rather than driven from outside is read off a
mutually exciting (Hawkes) model of call times (Hawkes 1971; Stowell et al. 2016). Autonomous recorders with limited
storage and battery often keep sound only when their detector fires often enough (triggered or threshold recording;
Hill et al. 2018). Here a segment of 4 or 5 minutes is stored only if it holds at least `min_calls` calls; 29 to 43 %
of the segments survive, and they hold 66 to 82 % of all calls.

1. **Storage selected by the content (new crux, default attractor).** Whether a segment is missing depends on the
   missing calls themselves (missing not at random; Rubin 1976), and an overwritten segment's calls still evoke
   responses in the stored segments that follow. The natural fit treats the stored segments as the record (the
   overwritten time as silent history): the first calls of every stored stretch lose their parents and are read as
   exogenous, so the response fraction is low on every file (fraction errors 0.030 to 0.123; outside `TOL_F` on five of six files, 3.1 times it on hidden_5). Burn-in, i.e. taking the fraction only from
   calls with a complete 600-s stored history, does not remove the bias (0.026 to 0.104; outside on three files): those calls are a minority and
   their history is the tilted stored record. Filling the gaps from the fitted model as missing at random fills them
   at the rate of the unselected process, far above what an overwritten segment can hold, and reads the surplus
   parents as a higher exogenous level (0.025 to 0.110, outside on four files). The correct treatment conditions every overwritten segment on holding fewer than `min_calls`
   calls, inside the latent-cause model: data augmentation (Tanner and Wong 1987) of the overwritten content.
2. **Co-evoked calls (from #393534).** One stimulus evokes several calls within 2 s; the record does not mark them,
   and they look like the fastest responses. Leaving the cluster term out misses by 0.13 to 0.55 on every file.
3. **Hidden persistent activity level (from #393534).** The exogenous rate varies with a form that is not given
   (Markov jumps, log-Ornstein-Uhlenbeck, semi-Markov regimes); leaving it out misses by 0.054 to 0.074 on four files (inside on hidden_2 and hidden_6). GPT-6's pooled
   level smoother (from #392739, with the overwritten time passed as outages, its own gap treatment) fails at its
   own width choice and at 6 and 30 minutes by 0.07 to 0.54 on every file.

Every flawed fit converges to a plausible answer without a warning sign; nothing in the stored record marks a call
whose parent was overwritten. The data are synthetic, so the truth is known by
construction. This is work for statisticians who fit self-exciting point processes to incomplete monitoring data.

**Physical premise.** One recorder, three species, 53,000 to 86,000 calls in 30 days (one call every one to three
minutes per species), of which 35,423 to 60,050 are stored. Response delays of seconds (scale `c` 2.2 to 16 s) match
counter-calling; an activity level persisting for 30 to 60 minutes with a daily cycle matches weather- and
motivation-driven calling (Sueur and Farina 2015). Idealisations, all stated in the instruction: the delay is a power
law truncated at 600 s, every call evokes responses by the same linear rule, the activity levels are independent,
detection is complete, and the storage rule counts every call.

**Expert time: about 22 hours** for a statistician who already fits Hawkes processes by EM: data diagnostics and the
missing-data mechanism (3 h), the cluster representation of co-evoked calls (4 h), the stochastic EM with
forward-filtering backward-sampling of the level (5 h), constrained augmentation of the overwritten segments with the
Metropolis-Hastings step (5 h), validation on simulations including the class edges (3 h), speed-up to fit the
600-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the complete record. Every sweep first
re-imputes each overwritten segment: it simulates the segment from the current model given the past (exogenous
calls at the sampled level, their co-evoked clusters, responses to earlier calls, cascades inside the segment),
rejects proposals with `min_calls` or more calls (up to 20 tries), and accepts the proposal with the
Metropolis-Hastings ratio (Hastings 1970) of the later calls it can evoke (the next 600 s) times the change of the
compensator of its responses. On the completed record it runs #393534's sweep: every call's cause (exogenous
leader, co-evoked follower within 2 s, or response within 600 s) by Gibbs sampling in time order, clusters with an
unrestricted size law (Janossy ratios `(n + 1) p_{n+1} / p_n`; Daley and Vere-Jones 2003), a Markov-jump level on a
41-point log grid sampled by forward filtering and backward sampling (Carter and Kohn 1994), and the M-step ($ A $ and
$ (c_j, \gamma_j) $ by the exact truncated likelihood with end-of-record censoring, cluster law, daily profile, level
parameters). 300 sweeps with a fixed seed, the second half averaged; the response fraction is the average label
probability of the stored calls. Approximations and their size: clusters are capped at 10 followers and the level lives on a 60-s, 41-point grid (as in #393534); an overwritten segment whose 20 proposals all overflow keeps its previous content for that sweep (at most 0.1 % of the overwritten segments per sweep: in the last sweep 6 of 6,154 on hidden_6 and 2 of 7,687 on hidden_5, the files with the highest threshold and the most overwritten segments); the MH ratio leaves out later calls that lead co-evoked clusters or follow a leader in another segment, and later calls whose parent lay in the replaced content are relabelled in the same sweep. For scale: dropping the MH step altogether (`nomh` below) moves the estimates on the shipped hidden files by at most 0.011 (matrix entry), 0.012 (spectral radius) and 0.013 (fraction). Run time in the agent image (2 CPUs, `--network none`, 4-core laptop): 194 s on hidden_1 (the largest hidden file, 60,050 stored calls; alone), 340 s on hidden_6 (57,391 stored calls, `min_calls` 14, the most overwritten content to impute; one other container running) and 227 s on hidden_2; every one of the 30 estimator runs of the five verifier runs finished within the 600-s limit, with two verifier streams in parallel. `solution/solve.sh` installs
it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 70801-70803 development, 70811-70816 hidden). The complete process
is #393534's: exogenous Cox calls `L_i(t) m_i s_i(hour)` with `s_i(h) = 1 + amp_i cos(2 pi (h - peak_i) / 24)` (`amp`
0.3 to 0.9) and a mean-1 level of log-sd 0.45 to 0.60 (jump and semi-Markov regimes of mean 2000 to 3600 s, log-OU
with correlation time 2400 to 3000 s); with probability 0.20 to 0.40 a stimulus evokes 1 + Poisson(1.0 to 1.5),
geometric (mean 1.8 to 2.5) or uniform (1 to 3..5) further calls at delays in [0.01, 2] s; every call evokes
Poisson($ A[i][j] $) responses at truncated-Lomax delays (hidden files: spectral radius 0.25 to 0.59, $ c $ 2.2 to
16 s, $ \gamma $ 0.42 to 0.88). Storage: segments of 240 or 300 s from time 0, stored if they hold at least
`min_calls` calls; `min_calls` (6 to 14) was fixed per specification once, on a pilot realisation (seed + 500, never
shipped), as the smallest threshold storing at most a target share (30 to 42 %) of the segments. Truth: the
generating $ A $, its spectral radius, and the realised share of response calls among the stored calls. Ranges per
dataset: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 35,423 to 60,050 stored calls,
30 days, three species), one after another, as an unprivileged user (uid 59999), and enforces every per-run limit
the instruction states, in `tests/test_state.py` itself and not only through the container's caps: 600 s wall-clock
(process group killed); 2 CPUs (`_sandbox` pins the program and all its children to two CPUs, and the `_Limits`
watchdog stops a run whose processes use more than 2 x 5 s + 0.5 s of CPU time in any 5-s window, which catches a
program that widens its own affinity); 4096 MB of memory (`_Limits` sums the proportional set size of all runner
processes every second; the program is also first in line for the kernel's out-of-memory killer); 10240 MB of disk
(a hard `RLIMIT_FSIZE` per file, and `_Limits` sums every byte the runner owns in its working directory and every
writable directory, plus deleted files it still holds open, every 2 s). A stopped run yields no output, so its
dataset fails `test_output_contract`; `test_run_limits` checks the pinning, the file cap and the OOM priority with a
probe launched exactly like the estimator. Isolation is the repository's verifier template (from #393534):
seccomp no-network filter (`test_graded_offline`), package allowlist (`test_package_allowlist`), output used
only on exit status 0, every runner process, runner-owned file and IPC object removed before and after each run, a
root-only reward directory with a protected zero (`reward.txt = 0` from before pytest until the final verdict,
rewritten on every abort path). The test session has a backstop of 4800 s (`tests/test.sh`) that a program within
the stated limits cannot reach (120 s network probe + 300 s package probe + 300 s limits probe + 6 x 600 s = 4320 s plus
cleanup);
`[verifier].timeout_sec = 5400` lies above it. `_contract` checks exactly the keys `response_matrix` (3 x 3) and
`response_fraction` (3), each key once, JSON numbers (not strings or booleans) parsed exactly, finite, non-negative,
fractions in [0, 1]. Then every matrix entry within `TOL_A`, the spectral radius recomputed from the submitted
matrix within `TOL_RHO` and every fraction within `TOL_F` (absolute). The reward is 1 only if all 28 checks pass.
Per-dataset values and errors go to `/logs/verifier/diagnostics.json` (never read by Harbor).

**Source of the expected values.** `tests/generate_data.py` (shipped for review) simulates the complete process in
the cluster representation, so every call carries its cause, and then applies the storage rule: the truth is the
generating $ A $, its spectral radius and the realised share of response calls among the stored calls of each
species. Nothing is fitted. Inside the verifier image `python3 /tests/generate_data.py /tmp/regen` reproduces every
hidden file, `ground_truth.json` and the development files byte for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.040`, `TOL_RHO = 0.035`, `TOL_F = 0.040`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the three correct methods over 45 fits: the reference on the six shipped
hidden files, on two fresh realisations of each hidden specification (seed + 1000 k) and on the three development
files, and the two correct alternatives (`nomh`, `ar_level`, below) on the shipped files and one fresh realisation
each. Worst errors 0.0283 (matrix entry, `ar_level`), 0.0262 (spectral radius, `nomh`), 0.0298 (fraction, `nomh`):
1.25 x 0.0283 = 0.0354 -> 0.040, 1.25 x 0.0262 = 0.0327 -> 0.035, 1.25 x 0.0298 = 0.0373 -> 0.040
(`solution/evidence/calibration_table.txt`). The independent comparator (below), on the same 12 files, stays
within these worst errors (0.026 / 0.024 / 0.029). The reference alone: worst 0.023 / 0.018 / 0.025, all on fits of
hidden_2's specification, whose species 0 responds with $ c = 2.5 $ s and a strong self-response, so that many
responses fall inside the 2-s co-evoked window (the #393534 cluster confound; every correct method is low there).

**Identifiability.** The storage rule is stated exactly and has no unknown parameter, so the observed-data
likelihood is a known functional of the complete process: the stored segments with their calls, and for every
overwritten segment only the event that it held fewer than `min_calls` calls, all of whose calls still act as
parents. Missing not at random, but with a known selection mechanism: nothing about the overwritten content is
assumed beyond the model and the bound. What the overwritten time hides is limited by the stated class: the
activity level cannot decorrelate faster than $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ (at least 0.75
across a 300-s segment, generated at most 0.60/1200 per second), its spread is bounded (SD at most 0.8 times the mean,
generated at most 0.66), and the count bound caps the overwritten content (on average 1.8 to 4.7 calls per
overwritten segment). The separation of responses from co-evoked clusters and the level is #393534's: outside 2 s
only responses and the persistent level create clustering; inside 2 s the stated kernel family ($ c_j \ge 2 $ s,
$ 0.4 \le \gamma_j \le 0.9 $) fixes the response mass from its shape beyond 2 s; co-evoked calls attach only to
exogenous calls. Class-edge attack (`edge_specs.py`, the reference once on each): a jump level at both the
correlation and the spread bound (SD 0.8 x mean, mean spacing 1200 s) (worst errors 0.016 / 0.005 / 0.007); a log-OU level at both bounds
(0.009 / 0.001 / 0.007); the storage rule of hidden_6 (`min_calls` 14) on a quieter record, 25.5 % of the segments stored
(0.016 / 0.006 / 0.012) (`edge_stress.txt`). Attainability on every hidden file: four correct methods with different level
models and gap treatments land within the tolerances on every fit (Tolerances, Controls).

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 559 s (with a second verifier stream running in parallel). Five verifier runs on that identical oracle artifact: reward 1 each (28 of 28 checks), 825 to 983 s per run of six datasets (two streams at once on a 4-core laptop), identical pytest outcomes and byte-identical `diagnostics.json` (the reference uses a fixed seed). Its errors on the hidden files: at most 0.022 (matrix entry), 0.019 (spectral radius), 0.019 (fraction). Reward fault probes: a test module that fails to import, the test-session backstop (shortened for the probe), SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok, crash, missing and invalid output, timeout) and on the resource paths, run with the memory and disk limits lowered to 200 MB and 100 MB and without a container CPU cap: a program that widens its own CPU affinity and keeps four processes busy, one holding 300 MB, one storing 120 MB under `/tmp` and one holding 120 MB in deleted files are each stopped without usable output, while four busy processes left on the two pinned CPUs keep their output; the `test_run_limits` probe passes. Regeneration inside the verifier image reproduces every shipped file byte for byte.

**Controls** (science controls and the three correct alternatives computed once outside the verifier by the scripts in `solution/evidence/` through `run_queue.py`, graded in the verifier image by replaying their stored outputs, keyed by the SHA-256 of `calls.csv`; baselines, exploits and probes run live; `control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 28 |
| `independent` | structurally independent correct method (`comparator.py`): 12-state Markov-modulated level, free values and transitions (Baum-Welch, persistence bound), sampled level path | 1 | 1 | 0 of 28 |
| `nomh` | correct alternative (`nomh_variant.py`): the reference without the MH correction of the augmentation | 1 | 1 | 0 of 28 |
| `ar_level` | correct alternative (`ar_level_variant.py`): log-AR(1) level (#393534's sampler) | 1 | 1 | 0 of 28 |
| `win` | stored segments only, overwritten time treated as silent history | 0 | 0 | 5 of 28 |
| `winint` | `win`, fraction only from calls with a complete 600-s stored history (burn-in) | 0 | 0 | 3 of 28 |
| `mar` | overwritten segments imputed from the fitted model without the storage constraint | 0 | 0 | 6 of 28 |
| `nolevel` | the reference without the activity level | 0 | 0 | 11 of 28 |
| `nocoev` | the reference without co-evoked clusters | 0 | 0 | 18 of 28 |
| `smoother_auto` | GPT-6's pooled level smoother, its own width choice, overwritten time as outages | 0 | 0 | 18 of 28 |
| `smoother_s3` | GPT-6's pooled level smoother, Gaussian width 6 min | 0 | 0 | 18 of 28 |
| `smoother_s15` | GPT-6's pooled level smoother, Gaussian width 30 min | 0 | 0 | 18 of 28 |
| `nop` | no program | 0 | 0 | 25 of 28 |
| `poisson_only` | no responses ($ A = 0 $, $ f = 0 $) | 0 | 0 | 18 of 28 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 17 of 28 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 15 of 28 |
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

Three correct methods that differ from the oracle score 1: the structurally independent comparator (a different level model) and two correct alternatives (`nomh`, a different treatment of the overwritten segments; `ar_level`, a different level model). Every control that omits a crux scores 0. The storage shortcuts fail on most but not all files (`win` on five of six, `winint` on three, `mar` on four); `nolevel` fails on four; `nocoev` and the three smoother widths fail on every file (Difficulty).

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Hastings, W. K. (1970). Monte Carlo sampling methods using Markov chains and their applications.
Biometrika 57(1), 97-109. Rubin, D. B. (1976). Inference and missing data. Biometrika 63(3), 581-592. Celeux, G. and
Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the
mixture problem. Computational Statistics Quarterly 2, 73-82. Tanner, M. A. and Wong, W. H. (1987). The calculation
of posterior distributions by data augmentation. Journal of the American Statistical Association 82(398), 528-540.
Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Daley, D. J.
and Vere-Jones, D. (2003). An Introduction to the Theory of Point Processes, Vol. I. Springer. Sueur, J. and Farina,
A. (2015). Ecoacoustics: the ecological investigation and interpretation of environmental sound. Biosemiotics 8(3),
493-502. Stowell, D., Gill, L. and Clayton, D. (2016). Detailed temporal structure of communication networks in
groups of songbirds. Journal of the Royal Society Interface 13(119), 20160296. Hill, A. P., Prince, P., Piña
Covarrubias, E., Doncaster, C. P., Snaddon, J. L. and Rogers, A. (2018). AudioMoth: evaluation of a smart open
acoustic device for monitoring biodiversity and the environment. Methods in Ecology and Evolution 9(5), 1199-1211.

Not run (author's decision): blind / model trials (difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
