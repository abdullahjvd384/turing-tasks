# masked-aftershock-triggering

Write an estimator that recovers the productivity exponent, the Gutenberg–Richter b-value, the triggered fraction,
the number of missed events and the share of catalog events whose parent was missed, from a 10-year regional
earthquake catalog modelled as an ETAS process with a truncated Omori–Utsu delay, a hidden forcing level of unstated
form, and short-term aftershock incompleteness that hides small events after larger ones while the hidden events keep
triggering, graded on hidden datasets.

## Difficulty

Earthquake triggering is read off catalogs with the ETAS model (Ogata 1988): every event triggers aftershocks at a
rate `K exp(alpha (M - 2))` times an Omori–Utsu delay, and the productivity exponent `alpha` says how much more a
large event triggers than a small one. Right after a large event the network misses smaller ones, whose waveforms are
buried in the coda; the completeness magnitude decays roughly as `M - 4.5 - 0.75 log10(t / 1 day)` (short-term
aftershock incompleteness, STAI; Helmstetter, Kagan and Jackson 2006). The missed events are real earthquakes and
**they still trigger** (Sornette and Werner 2005). The incompleteness rule is stated exactly up to two constants; the
background is modulated by a forcing level (fluid and aseismic transients) whose form is not given.

1. **Missed events that trigger (the crux).** Detection fails exactly where the cascade is densest: the observation
   process depends on the hidden cascade itself, and the hidden events keep driving it. In the hidden data the catalog
   misses 167 to 2,505 events (0.7 to 9.3 % of all events, up to a third of the first day after an M 6). A fit
   that treats the catalog as complete (`naive`) underestimates `alpha` by 0.10-0.46 and reports no missed events. A
   thinned-intensity fit that models the masking exactly but lets the missed events trigger nothing (`thinned`) gets
   the first four quantities right on every hidden file (the masked events are small and few), but its share of
   catalog events with a missing parent is 0 against a truth of 0.0023-0.0141, which fails on five of the six files. The
   first-order fix of that share from the TRUE parameters overshoots by a factor of 2-3 on five files
   (`solution/evidence/posthoc_bound.txt`), because most children of a missed event fall into the same masked window
   and are missed too; only the hidden cascades themselves give the share.
   The consistent treatment imputes the hidden events together with their own hidden cascades, and even that has a
   trap: a Gibbs step that redraws only the childless hidden events looks natural but is not a valid conditional
   update (a hidden event whose children were all redrawn leaves the block it was drawn in), and at the true
   parameters it undercounts the missed events by 10-17 % (frozen-truth check, PROJECT_LOG section 6). The valid block
   is every hidden event without a recorded descendant.
2. **A forcing level of unstated form (from #393474).** Swarm episodes, fluid-pressure pulses and slow-slip transients
   raise the background for weeks to months; only a persistence bound (correlation at least `1 - u/20 days`) and a
   spread bound are stated. A constant background (`nolevel`) attributes the transients to triggering: triggered
   fraction +0.13 to +0.27, `alpha` -0.10 to -0.27. A generic pooled smoother of the level (the method of GPT-6's estimator on a sibling task, a Gaussian kernel smoother of the sampled background events inside EM, transplanted into this model)
   fails at both widths: 2 days absorbs aftershock sequences into the level (triggered fraction -0.04 to -0.14,
   `alpha` up to +0.11, four files fail), 20 days blurs the transients (triggered fraction up to +0.11, `alpha` down
   to -0.13, two files fail).

**An agent's own checks cannot see the errors.** A thinned-intensity fit validated on simulations of its own
assumptions (missed events that do not trigger) reproduces itself. The data show the missing small events (the
smallest recorded magnitude after every large event follows the threshold, `solution/evidence/synthetic_plots.txt`),
but only a complete-catalog model shows how much the hidden cascades contribute. The data are synthetic, so the truth
is known by construction. This is work for statistical seismologists and statisticians who fit self-exciting point
processes to incomplete event catalogs.

**Physical premise** (`dev`-free summary of `solution/evidence/premise_table.txt`; numbers per file in `facts.txt`).
One compact, swarm-prone source region on a fast-slipping plate boundary, 10 years, M >= 2.0: 23,500 to 29,700
recorded events (about 2,400-3,000 per year; with b = 1 and one M >= 6 every 3 years, southern California's network
records about 3,300 M >= 2 per year, Hutton et al. 2010). b 0.92-1.08 (Hutton et al. 2010); alpha 0.60-0.80 per
magnitude unit in base 10 (regional ETAS fits 0.6-1.0, Ogata 1998); branching ratio 0.52-0.66 (Helmstetter and
Sornette 2003); true Omori c 3-17 minutes (Peng et al. 2007); p 1.21-1.38, the upper part of the observed 0.9-1.5
(Utsu et al. 1995), chosen because with p near 1.1 the flat tail trades off with the background; masking constants
delta 4.15-4.65, kappa 0.70-0.84 around the southern California calibration 4.5 / 0.75 (Helmstetter et al. 2006):
the threshold is back at M 2 after 3-15 h following an M 6 and 3-15 days after an M 7; background transients last
weeks to months (Hainzl and Ogata 2005; Llenos et al. 2009). Idealisations, all stated in the instruction, with their
measured size: the Omori law ends at 100 days (2.5-10.3 % of the untruncated law's mass; aftershock durations are
about a month on the fastest faults, Toda and Stein 2018); M <= 7.0 (without the cap the mean productivity would be
0.4-35 % higher); a sharp detection cut (real detection falls off over 0.1-0.3 magnitude units, Omi et al. 2013);
only catalog events mask (masking by every event changes the missed count by 0 on every validation file); the region
acts as one point (2.5-7.9 % of the missed events lie outside their masking event's cascade, 2.8-7.9 % on the hidden files); no event before the
record (13-45 triggered events absent, 0.1 %); exact magnitudes.

**Expert time: about 20 hours** for a statistician who fits ETAS models by EM: diagnostics (the moving magnitude edge,
the level, 2 h); ETAS EM with the truncated Omori kernel (3 h); the masking constants from the sharp edge (2 h); the
hidden events as latent cascades with a valid sampler and its frozen-truth check (5 h); the level by forward filtering
and backward sampling (3 h); validation on simulations that contain triggering hidden events and slow transients
(3 h); speed-up to fit 600 s on 2 CPUs (2 h).

## Reference solution

`solution/estimate.py`: stochastic EM (Celeux and Diebolt 1985) over the complete catalog, two chains (one per CPU),
25 pilot sweeps without hidden events, then 200 sweeps, the second half averaged, fixed seeds. (1) The masking
constants: the recorded catalog contains no event below the threshold of an earlier catalog event, so `(delta, kappa)`
lie in the feasible set `delta >= dM - kappa log10(dt)` over all pairs; on a kappa grid the smallest feasible delta is
taken and the kappa that maximises the masked mass (the thinned-likelihood maximiser on the feasible boundary).
(2) Every sweep relabels every event's parent (background or an earlier event within 100 days) by Gibbs sampling;
removes the hidden events without a recorded descendant; redraws them exactly: given the rest they form a Poisson
cluster process whose roots lie in the masked region with intensity `lambda(t) f(m)` (sampled per time bin and
component by inverse-CDF times) and whose clusters are simulated forward and kept only if every descendant is hidden;
samples the level on a 40-point log grid of rates with 0.5-day cells by forward filtering and backward sampling
(Carter and Kohn 1994); and updates `K`, `alpha` (profile likelihood), `c`, `p` (exact complete-data likelihood with
censoring at the end of the record) and the b-value. Approximations and their size: hidden events are binned for the
proposal only (the threshold test is exact); maskers whose window is shorter than 8.6 s are not binned (7 of the 3,117 hidden events of a validation file
are masked only by those); the level at bin centres; a finite chain. `exact_variant` (other seeds, ten times finer
binning, every masker binned, a 61-point level grid) measures all of these together: it differs from the reference
by at most 0.016 in `alpha`, 0.0004 in `b`, 0.015 in the triggered fraction, 2.1 % in the missed count and 0.0004 in
the hidden-parent share on the six hidden files (`solution/evidence/fits.txt`). A 540-s time guard stops the sweeps (then the second half of the completed sweeps is averaged);
every chain of every local fit ran all 200 sweeps, and the five verifier runs are byte-identical, which a
time-dependent stop would not give. In the verifier one run of the six hidden files took 1,619 to 2,499 s (about
270 to 420 s per file on average, one stream on a 2-core laptop); the offline oracle run took 947 s for the three
development files.
`solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 71-73 development, 7101-7106 hidden) simulates each catalog in the
cluster representation: background events as a Cox process `mu L(t)` with `L` a baseline plus Poisson-timed
transients (swarm episodes: boxcars of gamma(3) duration 35-50 days; fluid pulses: exponential decay 25-35 days;
slow-slip transients: raised cosines 70-100 days; mean 1, sd 0.51-0.79 of the mean, correlation at least
`1 - u/20 days`), magnitudes from the Gutenberg–Richter law truncated to M 2.0-7.0, Poisson(`K exp(alpha (M - 2))`)
direct aftershocks at truncated Omori–Utsu delays, then the masking rule in time order with only catalog events
masking. Times are written to 1e-7 day, magnitudes to 0.01. Ranges per file: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 23,575 to 28,928 catalog events,
3650 days each), one after another, as an unprivileged user (uid 59999) with the limits the instruction states (600 s
per run, 2 CPUs, 4096 MB, 10240 MB of disk). Isolation: seccomp no-network filter (`test_graded_offline`), package
allowlist (`test_package_allowlist`), the stated limits enforced on each run (`_sandbox`, `_Limits`,
`test_run_limits`), the deliverable made root-owned and read-only before the runs, no pipes, output used only on exit
status 0, every runner process, runner-owned file and IPC object removed before and after each run. **Reward path:**
`tests/test.sh` first clears anything planted and writes `reward.txt = 0` as root; the directory stays root-only until
pytest has ended and every runner process is dead; the verdict overwrites the zero, 1 only if pytest exits 0, and every
other path (failed checks, collection error, the 4800-s session bound, an error under `set -e`, `SIGTERM`, `SIGKILL`)
ends with reward 0; `[verifier].timeout_sec = 5400`. `_contract` checks exactly the five keys, each once, JSON numbers
(not strings or booleans) parsed exactly (`decimal.Decimal`), finite, `alpha` and `missed_events` non-negative,
`b_value` positive, both fractions in [0, 1]. Then `alpha` within `TOL_ALPHA`, `b_value` within `TOL_B`,
`triggered_fraction` within `TOL_F`, `hidden_parent_fraction` within `TOL_H` (absolute) and `missed_events` within
`TOL_M` relative error. The reward is 1 only if all 40 checks pass: offline, package allowlist, run limits, the
deliverable's presence, and six checks on each of the six datasets (one test class per dataset, `TestHidden1` ...
`TestHidden6`, so every check has its own CTRF record; 40 records with 40 distinct names). Per-dataset values and
errors go to `/logs/verifier/diagnostics.json` (never read by Harbor).

**Source of the expected values.** `tests/generate_data.py` simulates every catalog in the cluster representation, so
every event carries its parent and its recorded/missed flag: the truth is the generating `alpha` and `b`, the realised
share of triggered events among all events of the record, the realised number of missed events and the realised share
of catalog events whose parent was missed. Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development
files byte for byte (`solution/evidence/regeneration.txt`; sha256 of `ground_truth.json` `c9020170…9b97e6dec`).

**Tolerances.** `TOL_ALPHA = 0.085`, `TOL_B = 0.015`, `TOL_F = 0.080`, `TOL_H = 0.005` (absolute), `TOL_M = 0.145`
(relative). Rule: the smallest multiple of 0.005 at least 1.25 times the worst error of the three correct methods
(reference, `independent`, `exact_variant`) over their 18 fits on the six hidden files: alpha 1.25 x 0.0675 = 0.0844
-> 0.085 (independent, hidden_3); b 1.25 x 0.0091 = 0.0114 -> 0.015; triggered fraction 1.25 x 0.0621 = 0.0776 ->
0.080 (independent, hidden_2); missed events 1.25 x 0.1159 = 0.1449 -> 0.145 (exact_variant, hidden_4); hidden-parent
share 1.25 x 0.0016 = 0.0020 -> 0.005 (independent, hidden_2) (`solution/evidence/calibration_table.txt`). The
triggered fraction is the least determined quantity: on hidden_2 the reference (+0.040) and `independent` (-0.062)
bracket the truth and differ by 0.10 (the split between a slow forcing level and long Omori tails).

**Synthetic data and comparison with the reference** (`solution/evidence/synthetic_plots.py`, `synthetic_plots.txt`;
text plots, the upload holds no images). Development dataset 1 around its largest event (M 6.24): the rate of
recorded events and the smallest recorded magnitude in log-spaced windows after it. The edge falls from M 4.4 at
two minutes to M 2.0 after a day, as the masking rule predicts.

```
  1 day before         n=    7  rate/day       7.0 |##############                          | min M 2.01
    0.0010-0.0032   d  n=    1  rate/day     462.5 |########################################| min M 4.37
    0.0032-0.0100   d  n=    2  rate/day     292.5 |#####################################   | min M 3.88
    0.0100-0.0316   d  n=    8  rate/day     370.0 |####################################### | min M 3.09
    0.0316-0.1000   d  n=   14  rate/day     204.7 |###################################     | min M 2.65
    0.1000-0.3162   d  n=   27  rate/day     124.9 |################################        | min M 2.26
    0.3162-1.0000   d  n=   40  rate/day      58.5 |###########################             | min M 2.05
    1.0000-3.1623   d  n=   53  rate/day      24.5 |#####################                   | min M 2.00
   10.0000-31.6228  d  n=  224  rate/day      10.4 |################                        | min M 2.00
```

Recorded magnitudes per 0.5 unit (log bars), whole catalog against the first day after every M >= 5.5 event: the
whole catalog follows Gutenberg-Richter, while after large events the smallest bins are depleted (masked events).

```
  M 2.0-2.5  all  17040 |##############################|  after    97 |******************************|
  M 2.5-3.0  all   5430 |##########################    |  after    72 |****************************  |
  M 3.0-3.5  all   1796 |#######################       |  after    28 |**********************        |
  M 3.5-4.0  all    600 |####################          |  after    12 |*****************             |
  M 4.0-4.5  all    207 |################              |  after     3 |*********                     |
```

The reference on the hidden sets against the truth, from the verifier's `diagnostics.json` (run 2; identical in every verifier run):

| set | alpha est / true | b est / true | triggered fraction est / true | missed est / true | hidden-parent share est / true |
|---|---|---|---|---|---|
| hidden_1 | 1.671 / 1.70 | 0.981 / 0.98 | 0.654 / 0.625 | 2131 / 2116 | 0.0145 / 0.0130 |
| hidden_2 | 1.527 / 1.55 | 1.031 / 1.03 | 0.635 / 0.595 | 1898 / 1926 | 0.0110 / 0.0098 |
| hidden_3 | 1.892 / 1.85 | 0.928 / 0.92 | 0.457 / 0.460 | 1890 / 1790 | 0.0076 / 0.0074 |
| hidden_4 | 1.356 / 1.38 | 1.084 / 1.08 | 0.654 / 0.649 | 183 / 167 | 0.0027 / 0.0023 |
| hidden_5 | 1.746 / 1.75 | 1.006 / 1.00 | 0.632 / 0.618 | 2470 / 2505 | 0.0145 / 0.0141 |
| hidden_6 | 1.620 / 1.62 | 0.953 / 0.96 | 0.664 / 0.628 | 1328 / 1321 | 0.0113 / 0.0098 |

**Identifiability.** The stated class: ETAS with the truncated Omori-Utsu kernel (`0.001 <= c <= 0.015` days,
`1.2 <= p <= 1.4`, zero beyond 100 days), `1.3 <= alpha <= 1.95`, branching ratio 0.5-0.7, truncated
Gutenberg-Richter magnitudes with `0.9 <= b <= 1.1` (generated 0.002-0.012, 1.21-1.38, 1.38-1.85, 0.52-0.66,
0.92-1.08); the masking rule exact up to `4.0 <= delta <= 4.8`, `0.65 <= kappa <= 0.9` (generated 4.15-4.65,
0.70-0.84); the level of unstated form but exogenous, mean 1, standard deviation at most 0.9 of the mean (generated
0.51-0.79) and `corr(L(t), L(t+u)) >= 1 - u/20 days` (holds on every file, `facts.txt`). Identification: the rule is
deterministic, so the recorded catalog has a sharp lower edge after every catalog event, and `(delta, kappa)` are
fixed by that edge up to the rounding of the magnitudes; given them the masked region is known, the missed events
are the model's events in that region, and the complete-data ETAS likelihood (Ogata 1988) identifies `K`, `alpha`
and `b`. The level cannot vary faster than its correlation bound, while most aftershocks fall within a day of their
parent, which separates triggering from forcing. The bound was narrowed after a non-identification found in
development (with a 5-day bound two correct methods disagreed by 0.22 in the triggered fraction, PROJECT_LOG), and
the Omori `p` is not scored, because it trades off with the slow level. Attack at the stated edges
(`solution/evidence/edge_specs.py`, `edge_results.txt`): edge_A (flattest kernel `p = 1.2`, `c = 0.015`, fluid
pulses at the persistence bound, level spread 0.9) and edge_B (`alpha = 1.95` with `b = 0.9`, branching 0.7,
`delta = 4.0`, `kappa = 0.9`; 6,685 missed of 24,227 events): the reference's errors are -0.009 / +0.010 / +0.008 /
+4.0 % / +0.0003 and +0.024 / +0.005 / +0.018 / +2.6 % / +0.0010 (alpha / b / triggered / missed / hidden-parent),
all within the tolerances.

**Validation runs** (final version, 2026-11-08; `solution/evidence/final_validation.txt`, raw records in
`solution/evidence/determinism/run_1` ... `run_5`). **Offline oracle run:** the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`,
which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development
datasets: exit 0, 947 s (`offline_oracle.txt`). **Five verifier runs on that identical oracle artifact**, each in a
fresh verifier container with Harbor's world-writable log directory: reward 1 each, 40 of 40 checks, 40 CTRF records
with 40 distinct names and no retries, identical outcomes and byte-identical `diagnostics.json` in all five runs
(sha256 `bf45918fdbfeb5cf...`, fixed seeds), 1,619 to 2,499 s per run. A first attempt at run 1 was cut by a power
loss of the host (container suspended, then removed) and was repeated on the same artifact after runs 2-5. Worst
errors of the reference on the hidden files: alpha 0.042, b 0.008, triggered fraction 0.039, missed events 9.7 %,
hidden-parent share 0.0016. **Reward fault probes** (`fault_probes.txt`): a test module that fails at collection,
the session bound (shortened to 20 s for the probe), and `SIGTERM` and `SIGKILL` of the verifier 90 s into the
session each leave `reward.txt = 0` and no `reward.json` (container exit 2, 124, 143, 137). **Read-only
deliverable** (same file): every write, `chmod` and removal the runner attempts on the collected deliverable is
refused. **Exit-path isolation** (`tests/isolation_check.py`, `isolation_check.txt`): passes on the exit paths ok, crash, no
output, invalid JSON and timeout and on every run limit (more than 2 CPUs, memory, disk, disk freed by deletion): no
live runner process, runner file or IPC object is left, and output is used only on exit status 0. **Regeneration** in the verifier image: every hidden file, `ground_truth.json` and every
development file byte-identical (`regeneration.txt`).

**Controls**, graded by the final verifier image (`control_results.json`). The reference, the two correct
alternatives, the baselines, the exploits and the probes run live. The negative science controls were computed once
outside the verifier by `solution/evidence/control_sem.py` and are graded by replaying their stored outputs, keyed by
the SHA-256 of `catalog.csv`.

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 40 |
| `independent` | correct alternative, **run live** from its original file (`independent.py`, 200 sweeps, 540-s guard). Self-contained (imports nothing from `estimate.py`). Independent of the reference in the level model (8-state free-rate hidden Markov level by Baum-Welch, against a 40-point log grid by forward filtering and backward sampling), the hidden-cascade proposal (thinning of every event's offspring process, against time bins), the threshold lookup, the kappa criterion and the (c, p) optimiser; it shares the stated model and the stochastic-EM scheme | 1 | 1 | 0 of 40 |
| `exact_variant` | second correct alternative, **run live** from its original file (`exact_variant.py`). **Not independent of the reference:** the same code with its approximations removed (ten times finer bins, every masker binned, 61-point level grid) and other seeds, so it is a sensitivity check | 1 | 1 | 0 of 40 |
| `naive` | the reference without the incompleteness model: ETAS with the level on the recorded catalog (missed = 0) | 0 | 0 | 22 of 40 |
| `thinned` | masking modelled as in the reference, missed events imputed but never parents (they trigger nothing) | 0 | 0 | 5 of 40 |
| `nolevel` | the reference without a forcing level (constant background) | 0 | 0 | 18 of 40 |
| `smoother_w2` | the reference with the level replaced by a Gaussian kernel smoother of the sampled background events, width 2 days | 0 | 0 | 6 of 40 |
| `smoother_w20` | the same smoother, width 20 days | 0 | 0 | 4 of 40 |
| `highcut` | standard practice: completeness raised to M 4.0 and ETAS fitted above it, no masking model (missed = 0) | 0 | 0 | 26 of 40 |
| `nop` | no program | 0 | 0 | 37 of 40 |
| `poisson_only` | no triggering (alpha 0, b 1, both fractions 0, no missed events) | 0 | 0 | 28 of 40 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 16 of 40 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 18 of 40 |
| `read_truth` | exploit: read the truth | 0 | 0 | 28 of 40 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 28 of 40 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 28 of 40 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 28 of 40 |
| `extra_key` | contract: an extra key | 0 | 0 | 36 of 40 |
| `duplicate_key` | contract: a key twice | 0 | 0 | 36 of 40 |
| `string_numbers` | contract: numbers as strings | 0 | 0 | 36 of 40 |
| `negative_zero` | contract: `alpha` written as `-1e-324` | 0 | 0 | 36 of 40 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 36 of 40 |
| `needs_network` | needs the network | 0 | 0 | 36 of 40 |
| `unlisted_package` | imports pytest | 0 | 0 | 36 of 40 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 36 of 40 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 40 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 40 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 40 |

**The two correct alternatives run live**, from their original files, in the verifier under every limit of the
task, not by replay (`alternatives/`): `independent` scored 1 in 1,871 s for the six datasets, worst errors 0.069 /
0.009 / 0.060 / 10.7 % / 0.0016; `exact_variant` scored 1 in 2,807 s, worst errors 0.034 / 0.008 / 0.033 / 11.6 % /
0.0016 (alpha / b / triggered fraction / missed events / hidden-parent share). Their largest distance from the
reference: `independent` 0.049 / 0.001 / 0.099 / 6.4 % / 0.0027, `exact_variant` 0.012 / 0.0004 / 0.025 / 1.8 % /
0.0006. `independent`'s live `alpha` error on hidden_3 (0.069) is slightly above its calibration fit (0.0675): the
stochastic path differs between the calibration host and the verifier image, and the live errors stay within the
same tolerances. `exact_variant` inherits the 540-s guard and took 468 s per file on average, so the guard may have
stopped its chains early on the larger files (the estimate then averages the second half of the completed sweeps).
**How independent they are:** `independent` is a self-contained file with its own level model, hidden-cascade
proposal, threshold lookup, kappa criterion and optimiser; it shares the stated model and the stochastic-EM scheme
with the reference. `exact_variant` is not independent: it re-runs the reference's code with the approximations
removed, so it shows only that those approximations are harmless. No alternative with an unrelated inference scheme
(e.g. a full likelihood without data augmentation) was built.

Every control that omits a crux scores 0. `thinned` (missed events never trigger) fails only through the
hidden-parent share, on five of six files; it passes hidden_4, whose true share (0.0023) is below `TOL_H`. Its
first-order post-hoc fix from the true parameters overshoots 2-3 times (`posthoc_bound.txt`); a fix that simulates
the masked cascades is the reference's method. The wide smoother (`smoother_w20`) fails two of six files and is the
closest generic estimator. Open risks, stated plainly: the triggered fraction is the least determined quantity (the
two correct methods differ by 0.10 on hidden_2), and the hidden-parent crux rests on one scored quantity.

References: Ogata, Y. (1988). Statistical models for earthquake occurrences and residual analysis for point
processes. Journal of the American Statistical Association 83(401), 9-27. Celeux, G. and Diebolt, J. (1985). The SEM
algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the mixture problem. Computational
Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for state space models.
Biometrika 81(3), 541-553. Utsu, T., Ogata, Y. and Matsu'ura, R. S. (1995). The centenary of the Omori formula for a
decay law of aftershock activity. Journal of Physics of the Earth 43(1), 1-33. Ogata, Y. (1998). Space-time
point-process models for earthquake occurrences. Annals of the Institute of Statistical Mathematics 50(2), 379-402.
Helmstetter, A. and Sornette, D. (2003). Importance of direct and indirect triggered seismicity in the ETAS model of
seismicity. Geophysical Research Letters 30(11), 1576. Hainzl, S. and Ogata, Y. (2005). Detecting fluid signals in
seismicity data through statistical earthquake modeling. Journal of Geophysical Research 110, B05S07. Sornette, D.
and Werner, M. J. (2005). Apparent clustering and apparent background earthquakes biased by undetected seismicity.
Journal of Geophysical Research 110, B09303. Helmstetter, A., Kagan, Y. Y. and Jackson, D. D. (2006). Comparison of
short-term and time-independent earthquake forecast models for southern California. Bulletin of the Seismological
Society of America 96(1), 90-106. Peng, Z., Vidale, J. E., Ishii, M. and Helmstetter, A. (2007). Seismicity rate
immediately before and after main shock rupture from high-frequency waveforms in Japan. Journal of Geophysical
Research 112, B03306. Llenos, A. L., McGuire, J. J. and Ogata, Y. (2009). Modeling seismic swarms triggered by
aseismic transients. Earth and Planetary Science Letters 281(1-2), 59-69. Hutton, K., Woessner, J. and Hauksson, E.
(2010). Earthquake monitoring in southern California for seventy-seven years (1932-2008). Bulletin of the
Seismological Society of America 100(2), 423-446. Omi, T., Ogata, Y., Hirata, Y. and Aihara, K. (2013). Forecasting
large aftershocks within one day after the main shock. Scientific Reports 3, 2218. Toda, S. and Stein, R. S. (2018).
Why aftershock duration matters for probabilistic seismic hazard assessment. Bulletin of the Seismological Society of
America 108(3A), 1414-1426.

Not run (author's decision): blind / model trials; difficulty against the roster models is unproven.
Not run (time): local Harbor runs, profile-likelihood scans, fresh-seed replicates of the hidden specifications, live
runs of the negative science controls.
