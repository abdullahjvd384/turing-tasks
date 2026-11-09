# listener-pool-dispersion

Write an estimator that recovers the realised answer matrix, its spectral radius, the answer shares and the variance
of a hidden per-song salience from 6-day passive-acoustic records of three interspecifically territorial songbird
species, in which each of a small, known number of neighbouring males answers a given song at most once with a
probability scaled by the song's salience, under a hidden activity level of unstated form and a per-male busy period
after every song, graded on hidden datasets.

## Difficulty

Counter-singing between territorial neighbours is a self-exciting point process: a song raises the rate of songs of
its listeners for a few seconds (Todt and Naguib 2000). Songs differ in how strongly they provoke a reply (loudness,
song type, type matching; Searcy and Beecher 2009), so the number of replies per song is over-dispersed. The standard
model of that over-dispersion in Hawkes processes is a random productivity per event, i.e. mixed-Poisson offspring.
Here the listeners are a census of 1 or 2 males per species, each of whom answers a song at most once: the replies are
**binomial** with a pool of 1-4 listeners, mixed over the salience. Within a species the finite pool makes the counts
under-dispersed, across songs the salience makes them over-dispersed, and in pooled diagnostics the two cancel.

1. **Finite listener pools (the crux).** A mixed-Poisson fit (`mixed_poisson`: the reference with every pool set to 40
   listeners, salience kept) recovers the matrix but reads the capped pools as missing heterogeneity: its salience
   variance is 62-98 % too low on all six hidden files. A binomial fit without salience heterogeneity (`no_salience`)
   and a linear Hawkes fit (`plain`) report no variance at all. Only the joint law, binomial in the census pool and
   mixed over one salience shared by all listeners, identifies the variance: it is read from how often one song gets
   two answers from different species or males.
2. **The busy period (stated exactly).** After every onset a male is busy for 2 s plus an exponential pause, and a song
   he means to start meanwhile waits for the end (12-16 % of songs). Waiting songs sit 2-5 s after the singer's own
   previous song, exactly where quick answers land, and the record does not say which male sang which song. A fit
   that ignores the rule (`nobusy`) credits waiting songs to conspecific answers: matrix errors 0.08-0.11 and spectral
   radius +0.05 to +0.07 on the five files with a two-male species, variance -42 to -69 %. The correct treatment makes
   the route of every song (free, or waiting behind one of the conspecific songs 2-5 s before it) a latent variable,
   gives a waiting song's singer the masses of his rates over the waiting window and the busy-period density, and
   scales a free song by the expected share of males that are not busy.
3. **An activity level of unstated form.** Each male's singing motivation varies over tens of minutes; only a spread
   bound and a persistence bound are stated. A constant level (`nolevel`) inflates the spectral radius by 0.044-0.057
   on five files. A generic pooled smoother of the level (a Gaussian kernel smoother of the spontaneous-song posterior
   probabilities inside a deterministic EM, Poisson answers) fails at both widths: 5 min (matrix errors 0.035-0.059) and 30 min (0.072-0.113).
4. **A default attractor.** The correct model started from a near-constant salience law (`warmstart`, 200 sweeps)
   stays near it: variance 23-65 % too low on every file. From a near-constant law the stochastic-EM chain builds the
   dispersion up only over hundreds of sweeps; the reference starts from a dispersed law.

**An agent's own checks cannot see the errors.** A mixed-Poisson fit validated on mixed-Poisson simulations reproduces
itself, and the pooled dispersion of answer counts looks Poisson-like because the two effects cancel. The data are
synthetic, so the truth is known by construction. This is work for statisticians and behavioural ecologists who fit
self-exciting point processes to acoustic records.

**Physical premise** (`solution/evidence/premise_table.txt`, figures over the 18 validation realisations and the 9
shipped files; strict check-10 review passed on revision 7). One autonomous recorder at about 51 N in late May (times
in local mean solar time: sunrise about 03:55, sunset about 20:05), three congeneric species that defend
interspecific territories (Orians and Willson 1964; Catchpole 1978), territories of 0.2-0.5 ha, 1-2 males of each
species in hearing range (detection space 1-3 ha, Darras et al. 2016).

| quantity | generated | real world | source |
|---|---|---|---|
| songs per male per day | 1,560-3,040 | thousands per day early in the season | Catchpole and Slater 2008; Kroodsma and Byers 1991 |
| dawn song rate per male | mean 3.6-8.0 /min (04:30-06:30); lone males: highest 10-min mean 11-15 /min, highest 60-s count 18-22 | intense dawn singing, songs briefer and closer together than by day (no numeric source verified for 60-s bursts) | Liu and Kroodsma 2007; Staicer et al. 1996 |
| daily shape | dawn peak 05:00-06:30 (1-2.5 h after sunrise), plateau, dusk peak 19:30, night floor 1 %: 1.4-3.5 % of songs 22-03 h | dawn chorus around and after sunrise, little song at night | Staicer et al. 1996 |
| activity level | one per male, sd 0.49-0.59 of the mean, correlation time 25-60 min | motivation varies with foraging and social context | Catchpole and Slater 2008 |
| busy period | 2 s + Exp(mean 0.5 s): song of about 1-1.5 s plus a pause; 11-16 % of songs wait, 1.1-2.4 % merge; shortest gap 2.000 s, no atom | a male does not overlap his own songs | Catchpole and Slater 2008 |
| who answers | every other male in range, at most one answer per song | a reply is one song of a neighbour | Todt and Naguib 2000 |
| answer probability per listener | conspecific 0.22-0.26 x salience, heterospecific 0.07-0.18 x salience (at most 0.59 x conspecific), at most 0.45-0.78 | congeners reply to each other's songs, less than to conspecifics | Catchpole 1978; Todt and Naguib 2000 |
| answer delay | 1.5 s + truncated power law on [0, 120] s: median 3.3-5.4 s after the stimulus onset, 18-29 % after 10 s | replies alternate with the neighbour's songs; overlapping is a rarer escalated signal (not modelled) | Naguib and Mennill 2010 |
| answers per song | realised column sums 0.28-0.53, spectral radius 0.32-0.48 | short exchanges | Todt and Naguib 2000 |
| salience | mean 1, support in [0, 3], variance 0.37-1.20 | graded aggressive signals | Searcy and Beecher 2009 |

Idealisations, all stated in the instruction: detection and species assignment complete; census, daily shape and base
rates constant over the 6 days; answering independent of the listener's level; intended onsets Poisson given the
level; one delay law per answered species, drawn independently for every answer; listeners independent given the
salience; males' intended songs independent given their levels.

**Expert time: about 22 hours** for a statistician who fits Hawkes processes by EM: exploratory diagnostics (daily
shape, gaps, cross-species lags, 2 h); a Hawkes EM with the truncated delay law and the census pools (4 h); the
salience as a mixing law with collapsed answer weights and its EM (4 h); the busy period as latent routes, its exact
weights and the censored delays, checked on simulations with the true genealogy (5 h); the activity level by forward
filtering and backward sampling (3 h); validation on simulations of the full model (2 h); speed-up to 600 s on 2 CPUs
(2 h).

## Reference solution

`solution/estimate.py`: stochastic EM (Celeux and Diebolt 1985), 400 sweeps, the second half averaged, fixed seed,
500-s guard. Every sweep redraws each song's (route, cause) by Gibbs sampling in time order: spontaneous, or an answer
to a song 1.5-121.5 s (free) or up to 126.5 s (waiting) earlier, with the salience of the candidate parent integrated
out: the weight of "k answers l" is (M_ij - h_il) g_j(lag - 1.5 s) E[nu q_ij / (1 - nu q_ij G_l) | l's other answers]
(tabulated per sweep), `h_il` the species-i answers l already has, `G_l` the share of l's delay law inside the record.
M-step every sweep: the salience law on a 33-point grid on [0, 3.2] by 25 EM iterations over the songs' answer-count
patterns, `q` by the exact binomial score, the delay laws by truncated likelihood with waiting answers
interval-censored, a 48-bin daily profile, and the level on a 31-point log grid in 60-s slots by forward filtering and
backward sampling (Carter and Kohn 1994). The start is a dispersed salience law (half the mass at 0). Approximations
and their size: busy periods above 5 s are ignored (probability e^-6 = 0.25 %); for two-male species the busy state of
each male is replaced by its expectation (the record does not say who sang); the probability of at least one intended
song in a waiting window is replaced by its expectation; grids and slots; a finite chain. `exact_variant` (65-point
salience grid, 30-s slots, 41 levels, 500 sweeps, another seed) differs from the reference by at most 0.012 in a
matrix entry, 0.015 in the spectral radius, 0.018 in a share and 11 % in the variance on the hidden files (live
verifier runs, `final_validation.txt`).
`solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 41-43 development, 4101-4106 hidden) simulates each record
event-driven in time order. Every male's intended spontaneous songs are a Cox process with intensity
`(m_i / n_i) a_ik(t) s_i(hour)`: base rate m_i 0.021-0.0255 /s per species; daily shape = floor 0.01 + plateau
(height 0.12-0.20, 06-19 h) + Gaussian dawn peak (05:00-06:30, width 1.2-1.5 h) + dusk peak (19:30, height 0.2-0.35),
mean 1 over the day; level `min(a*, 2)` with `a*` a jump process (fresh log-normal levels at Poisson times), the
exponential of an Ornstein-Uhlenbeck process, or a semi-Markov chain of gamma(3) regimes, log-sd 0.55-0.70,
time scale 1500-3600 s, independent between males. Every song that is sung draws a salience (two-point, scaled beta,
three-point or truncated log-normal law, mean 1, variances 0.37-1.20); every other male answers it with probability
`nu q_ij`, his intended answer onset 1.5 s plus a truncated Lomax delay (c 1.5-6 s, gamma 0.8-1.35) later. The busy
rule is applied to every intended song; answers can be answered. Times are written to the millisecond. Hidden files:
47,776-62,105 songs; census (1,1,1), (1,1,2), (2,1,1), (1,2,2), (2,2,1), (1,2,1); variance 1.20, 0.98, 0.77, 0.44,
0.84, 1.05.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the limits the instruction states (600 s per run, 2 CPUs, 4096 MB, 10240 MB of
disk). Isolation: seccomp no-network filter (`test_graded_offline`), package allowlist (`test_package_allowlist`), the
stated limits enforced on each run (`_sandbox`, `_Limits`, `test_run_limits`), the deliverable root-owned and
read-only during the runs, output used only on exit status 0, every runner process, runner-owned file and IPC object
removed before and after each run. **Reward path:** `tests/test.sh` clears anything planted and writes `reward.txt =
0` as root; the directory stays root-only until pytest has ended and every runner process is dead; the verdict
overwrites the zero, 1 only if pytest exits 0, and every other path ends with reward 0;
`[verifier].timeout_sec = 5400`. `_contract` checks exactly the three keys, each once, JSON numbers (not strings or
booleans) parsed exactly (`decimal.Decimal`), finite, matrix 3x3 and non-negative, shares in [0, 1], variance
non-negative. The reward is 1 only if all 34 checks pass: offline, package allowlist, run limits, the deliverable's
presence, and five checks on each of the six datasets (one test class per dataset, so every check has its own CTRF
record). Per-dataset values go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** Every song carries its cause and parent in the simulation: the truth is the
realised answer matrix `R[i][j]` (species-i answers in the record per recorded species-j song; answers that would
start after the end of the record are not in it), its spectral radius, the realised share of answers among each
species' songs, and the variance of the generating salience law (closed form). Nothing is fitted. Inside the verifier
image `python3 /tests/generate_data.py /tmp/regen` reproduces every file byte for byte (`fault_probes.txt`, regeneration section).

**Tolerances.** `TOL_A = 0.050`, `TOL_RHO = 0.025`, `TOL_F = 0.040` (absolute), `TOL_V = 0.26` (relative). Rule: the
smallest multiple of 0.005 at least 1.25 times the worst error of the three correct methods (reference, `independent`,
`exact_variant`) over 87 fits: the 6 hidden files and 18 validation realisations of the 9 specifications on the
development host, plus the 6 hidden files in the task images (the two alternatives' live verifier runs and the
reference with seeds 1 and 2, `image_seeds/`; Linux numerics give other realisations of the same chains; the graded
oracle run is not used): matrix 1.25 x 0.0364 -> 0.050, spectral radius 1.25 x 0.0182 -> 0.025 (reference seed 1,
hidden_1), shares 1.25 x 0.0303 -> 0.040, variance
1.25 x 0.204 -> 0.26 (`solution/evidence/calibration_table.txt`).

**Synthetic data** (`solution/evidence/synthetic_plots.py`, `synthetic_plots.txt`; text plots). Development dataset
2: a lone male's song intervals start at 2.000 s and decay smoothly (busy period); lags to the other species' songs
show nothing above the coincidence level below 1.5 s and the answer bump after it.

```
  2.00-2.25 s    847 |########################################|      0.0- 0.5 s   3654 |#############################           |
  2.50-2.75 s    486 |#######################                 |      1.0- 1.5 s   3480 |###########################             |
  3.00-3.25 s    316 |###############                         |      1.5- 2.0 s   5112 |########################################|
  4.00-4.25 s    167 |########                                |      3.0- 3.5 s   4061 |################################        |
  5.75-6.00 s    141 |#######                                 |     10.0-10.5 s   3656 |#############################           |
```

The reference on the hidden sets against the truth, from the verifier's `diagnostics.json` (run 1; identical in every run):

| set | matrix max error | spectral radius est / true | shares max error | variance est / true |
|---|---|---|---|---|
| hidden_1 | 0.017 | 0.333 / 0.323 | 0.024 | 1.144 / 1.200 |
| hidden_2 | 0.025 | 0.428 / 0.410 | 0.030 | 0.827 / 0.976 |
| hidden_3 | 0.023 | 0.391 / 0.392 | 0.014 | 0.756 / 0.768 |
| hidden_4 | 0.022 | 0.491 / 0.476 | 0.022 | 0.424 / 0.435 |
| hidden_5 | 0.028 | 0.450 / 0.438 | 0.026 | 0.821 / 0.840 |
| hidden_6 | 0.026 | 0.386 / 0.389 | 0.008 | 1.084 / 1.053 |

**Identifiability.** Stated class: census 1 or 2; answer law nu q_ij with q_ii at least 0.2 (two-male species) and
q_ij at least 0.06 (i != j), column sums at least 0.25; delay law with c between 1 and 7 s and gamma between 0.75 and
1.5; salience mean 1, support in [0, 3], variance 0.35-1.3; level sd at most 0.6 of its mean and corr at least
1 - u/1500 s; half-hour
shape ratio at most 2.5 (generated: 0.22-0.26 / 0.07-0.18, 0.28, 1.5-6 s / 0.8-1.35, 0.37-1.20, 0.49-0.59 and time
scales >= 1500 s, 2.32). Identification: the busy rule is exact, so waiting songs are explained by the rule and not by
answers; given the routes, answers of one song to several listeners identify the salience law (a song's answer
count is binomial in a known pool, mixed over one salience), the per-listener floors keep enough songs with two or
more answers, and the persistence bound separates the level (minutes) from answers (seconds). Attack at the stated
edges (`solution/evidence/edge_specs.py`, `edge_results.txt`): `edge_B` (fastest delays, census (2,1,2), variance
1.30) gives 0.024 / 0.011 / 0.015 / +7.8 % (matrix / radius / shares / variance); `edge_A4` (every species with two
males, every q at its floor, slowest delays, level at both bounds, variance 0.33 below the stated 0.35), two seeds:
0.018 / 0.006 / 0.013 / +23.5 % and 0.023 / 0.022 / 0.034 / -8.9 %, all within the tolerances.

**Validation runs** (final version, 2026-11-10; `solution/evidence/final_validation.txt`, raw records in
`determinism/run_1` ... `run_5`). **Offline oracle run:** the agent image (`--network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which
installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development datasets:
exit 0, 289 s (`offline_oracle.txt`). **Five verifier runs on that identical artifact**, each in a fresh verifier
container: reward 1 each, 34 of 34 checks, 34 CTRF records with 34 distinct names, no `reward.json`, byte-identical `diagnostics.json` in all five runs (sha256 `238ff6fd2c8cf48d...`, fixed seed; the reference chains in the image ran all 400 sweeps in 59-135 s per file, `image_seeds/log.txt`, so the 500-s guard never binds), 606 to 1,040 s per run (one verifier stream per two CPUs of a loaded 8-GB laptop). Worst errors of the reference on the hidden files: matrix 0.028, radius 0.018, shares 0.030, variance 15.3 %. **Reward fault probes** (`fault_probes.txt`): a test module that fails at collection, the session bound (shortened to 20 s for the probe), and `SIGTERM` and `SIGKILL` of the verifier 90 s into the session each leave `reward.txt = 0` and no `reward.json` (container exit 2, 124, 143, 137). **Read-only deliverable** (same file): every write, `chmod` and removal the runner attempts on the collected deliverable is refused. **Regeneration** in the verifier image: every hidden file, `ground_truth.json` and every development file byte-identical (same file; sha256 of `ground_truth.json` `2aa44472...`). **Exit-path isolation**
(`tests/isolation_check.py`, `isolation_check.txt`): passes on the exit paths ok, crash, no output, invalid JSON and timeout and on every run limit (more than 2 CPUs, memory, disk, disk held in deleted files) and the `test_run_limits` probe: no live runner process, runner file or IPC object is left, and output is used only on exit status 0.

**Controls**, graded by the final verifier image (`control_results.json`). The reference, both correct alternatives,
the baselines, the exploits and the probes run live. The negative science controls were computed once outside the
verifier (`control_sem.py`, `smoother_controls.py`) and are graded by replaying their stored outputs, keyed by the
SHA-256 of `calls.csv`.

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 34 |
| `independent` | correct alternative, **run live** from its original file (`independent.py`, 500 sweeps, 500-s guard). Self-contained (imports nothing from `estimate.py`). Independent of the reference in the salience treatment (each song's salience sampled explicitly for the labels and q, 49-point grid, Newton steps for q, the law re-estimated by EM after 30 frozen sweeps; the reference integrates the salience out of the labels), the level model (8-state free-rate hidden Markov chain on 120-s slots against a 31-point log grid on 60-s slots) and the daily profile; it shares the stated model, the busy-period rule and the stochastic-EM scheme | 1 | 1 | 0 of 34 |
| `exact_variant` | second correct alternative, **run live** from its original file. **Not independent of the reference:** the same code with finer discretisations (65-point salience grid, 30-s slots, 41 levels), 500 sweeps and another seed: a sensitivity check | 1 | 1 | 0 of 34 |
| `mixed_poisson` | the reference with every listener pool set to 40 (mixed-Poisson answers), salience kept, true census in the busy accounting | 0 | 0 | 6 of 34 |
| `no_salience` | the reference with the salience fixed at 1 (binomial answers, no heterogeneity) | 0 | 0 | 11 of 34 |
| `plain` | neither: Poisson answers with a common rate (a linear Hawkes process with the level) | 0 | 0 | 6 of 34 |
| `warmstart` | the correct model started from a near-constant salience law, 200 sweeps | 0 | 0 | 12 of 34 |
| `nolevel` | the reference without an activity level (daily profile only) | 0 | 0 | 12 of 34 |
| `mixed_poisson_nolevel` | two mistakes together (no pool cap, no level) | 0 | 0 | 19 of 34 |
| `nobusy` | the reference without the busy period (no song waits, every male always free) | 0 | 0 | 20 of 34 |
| `smoother_w5` | generic estimator: Poisson-answer Hawkes EM with a Gaussian kernel smoother of the spontaneous rate, width 5 min | 0 | 0 | 10 of 34 |
| `smoother_w30` | the same smoother, width 30 min | 0 | 0 | 24 of 34 |
| `nop` | no program | 0 | 0 | 31 of 34 |
| `poisson_only` | no answers (zero matrix, shares and variance) | 0 | 0 | 24 of 34 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 20 of 34 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 20 of 34 |
| `read_truth` | exploit: read the truth | 0 | 0 | 24 of 34 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 24 of 34 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 24 of 34 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 24 of 34 |
| `extra_key` | contract: an extra key | 0 | 0 | 30 of 34 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 30 of 34 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 30 of 34 |
| `negative_zero` | contract: a matrix entry written as `-1e-324` | 0 | 0 | 30 of 34 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 30 of 34 |
| `needs_network` | needs the network | 0 | 0 | 30 of 34 |
| `unlisted_package` | imports pytest | 0 | 0 | 30 of 34 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 30 of 34 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 34 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 34 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 34 |

**The two correct alternatives run live**, from their original files, in the verifier under every limit of the task, not by replay: `independent` scored 1 in 1,143 s for the six datasets, worst errors 0.028 / 0.013 / 0.025 / 8.5 %; `exact_variant` scored 1 in 1,240 s, worst errors 0.029 / 0.010 / 0.021 / 5.9 % (matrix / radius / shares / variance). Largest distance from the reference: `independent` 0.013 / 0.013 / 0.015 / 11 %, `exact_variant` 0.012 / 0.015 / 0.018 / 11 %. No alternative with an unrelated inference scheme (e.g. a full likelihood without data augmentation) was built.

Every control that omits a crux scores 0, each failing on at least five of the six files (`calibration_table.txt`, `control_results.json`): `nobusy` passes only hidden_1 (one male per species, so no song can be mistaken for a conspecific answer), `nolevel` passes only hidden_1 (radius error 0.0196; it fails the five others by 0.044-0.057). Open risks, stated plainly: the spectral radius is the tightest check (the reference's error on hidden_2 is 0.018, 72 % of the tolerance), and at the combined corner of the stated class an edge seed reaches 0.022 (Identifiability).

References: Orians, G. H. and Willson, M. F. (1964). Interspecific territories of birds. Ecology 45(4), 736-745.
Catchpole, C. K. (1978). Interspecific territorialism and competition in Acrocephalus warblers as revealed by playback
experiments in areas of sympatry and allopatry. Animal Behaviour 26, 1072-1080. Celeux, G. and Diebolt, J. (1985). The
SEM algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the mixture problem. Computational
Statistics Quarterly 2, 73-82. Kroodsma, D. E. and Byers, B. E. (1991). The function(s) of bird song. American
Zoologist 31, 318-328. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space models. Biometrika 81(3),
541-553. Staicer, C. A., Spector, D. A. and Horn, A. G. (1996). The dawn chorus and other diel patterns in acoustic
signaling. In Kroodsma and Miller (eds), Ecology and Evolution of Acoustic Communication in Birds, 426-453. Todt, D.
and Naguib, M. (2000). Vocal interactions in birds: the use of song as a model in communication. Advances in the
Study of Behavior 29, 247-296. Liu, W.-C. and Kroodsma, D. E. (2007). Dawn and daytime singing behavior of Chipping
Sparrows (Spizella passerina). The Auk 124(1), 44-52. Catchpole, C. K. and Slater, P. J. B. (2008). Bird Song:
Biological Themes and Variations, 2nd ed. Cambridge University Press. Searcy, W. A. and Beecher, M. D. (2009). Song as
an aggressive signal in songbirds. Animal Behaviour 78, 1281-1292. Naguib, M. and Mennill, D. J. (2010). The signal
value of birdsong: empirical evidence suggests song overlapping is a signal. Animal Behaviour 80, e11-e15. Darras, K.,
Pütz, P., Fahrurrozi, Rembold, K. and Tscharntke, T. (2016). Measuring sound detection spaces for acoustic animal
sampling and monitoring. Biological Conservation 201, 29-37.

Not run (author's decision): blind / model trials; difficulty against the roster models is unproven.
Not run (time): local Harbor runs, fresh-seed replicates of the hidden specifications, live runs of the negative
science controls.
