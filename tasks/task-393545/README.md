# depressing-synapse-coupling

Write an estimator that recovers the resting coupling matrix (synaptic efficacy 1), its spectral radius and the
evoked fractions of three neurons from spike trains recorded in blocks with artifact gaps, where every spike's
evoked output is scaled by short-term synaptic depression of unstated form and the background carries a randomly
varying network-state level of unstated form.

## Difficulty

How strongly neurons drive each other is read off a mutually exciting (Hawkes) model of their spike times
(Truccolo et al. 2005; Pernice et al. 2011): the coupling matrix, its spectral radius (how close the circuit is to
runaway activity) and the share of spikes evoked by other spikes. The model here is the multivariate Hawkes process
of order-flow and spike-train analysis (truncated power-law transmission delays, a hidden background level, recording blocks,
artifact gaps in which spikes continue unseen) with one mechanism every cortical synapse has:
**short-term depression** (Tsodyks and Markram 1997; Abbott et al. 1997). A spike drains its synapses, so a spike
that follows its neuron's own recent spikes evokes fewer spikes; the efficacy recovers within 500 ms.

1. **Depression turns the linear model's answer into a different quantity (new crux, default attractor).** The
   scored matrix is the *resting* coupling (efficacy 1). A linear Hawkes fit, however well the level is handled,
   estimates the activity-weighted coupling $ A \bar e $ (mean efficacy at the spikes 0.48-0.77 here), and its
   fitted matrix looks plausible: subcritical, spectral radius 0.43 to 0.66 on the hidden files, nothing in the fitted
   model itself flags the problem.
   A linear Hawkes EM with the hidden level handled exactly (`noeff`) reads rho 0.19 to 0.59 too low on the six
   hidden files (2.7 to 8.4 times the tolerance) and GPT-6's pooled smoother 0.18 to 0.59 at every width tried.
2. **The resting network may be supercritical (a hidden-constraint trap).** Depressing synapses keep a network
   stable whose resting radius exceeds 1 (Levina, Herrmann and Geisel 2007); three hidden sets have
   rho(A) = 1.04 to 1.25 while the activity-weighted radius is 0.57 to 0.67. The habitual stationarity constraint
   of Hawkes fitting, rho < 1, is wrong here: the reference's own fit projected to rho = 0.99 (`rho_capped`) fails
   hidden_4 and hidden_6 (3.7 and 1.6 times the tolerance) and hidden_2 (1.1 times, rho(A) = 1.04).
3. **The depression form is not given (not counted as a crux).** Only its class is stated (a deterministic function of the neuron's own
   earlier spikes, recorded or not; 1 after 500 ms of silence; monotone in the history and in time). The hidden
   sets use three forms (Tsodyks-Markram resource with linear recovery, per-spike age factors, a spike-count
   divisive law). The textbook parametric default, Tsodyks-Markram with exponential recovery (`tm`), and an
   efficacy indexed by the time since the latest spike only (`renewal`) are each biased on some forms: `tm` fails
   1 of 6 files (1.15 times the tolerance), `renewal` 2 of 6 (worst 1.45 times); they score 0, but only narrowly,
   so the form alone is not claimed as a barrier: an agent with a reasonable flexible depression model can get it
   right. The barrier is items 1, 2 and 4.
   The identifying fact is the 500-ms rule: 19-27 % of each neuron's spikes carry efficacy exactly 1 and pin
   $ A $; every other efficacy is a nuisance to be modelled flexibly. Spikes inside artifact gaps deplete and
   evoke unseen.
4. **Hidden persistent network-state level.** The background varies with a level of unstated form
   (Markov jump regimes of mean 0.45-0.9 s on four files, a log-Ornstein-Uhlenbeck level on two); dropping it
   (`nolevel`) fails 2 of 6 files (2.9 and 1.5 times the tolerance, both through the evoked fractions): the
   weakest of the three.

**Physical premise.** Three strongly coupled units of a dissociated cortical culture on a multi-electrode array,
where recurrent excitation is strong enough to ignite network bursts that short-term depression terminates
(Wagenaar, Pine and Potter 2006; Eytan and Marom 2006). Every generator effect against its real-world range:

| Effect | Generated | Real-world range | Source |
|---|---|---|---|
| spike-transmission filter $ g_j $ | truncated power law, scale 1-5 ms, exponent 1-2, cut at 100 ms; median delay 0.4-5 ms, at least 95 % of the mass within 50 ms | monosynaptic cross-correlogram peaks 1-5 ms after the presynaptic spike, decaying over the membrane time constant (10-30 ms) | Fetz and Gustafsson 1983; Ostojic, Brunel and Hakim 2009 |
| resting coupling $ A $ | entries 0-1.05, spectral radius 0.62-1.25 | strongly coupled culture networks are near or above the burst threshold at rest; depression stabilises them | Eytan and Marom 2006; Levina, Herrmann and Geisel 2007 |
| depression | mean efficacy at the spikes 0.48-0.77, full recovery within 500 ms; release fraction 0.3-0.6 per spike | utilisation 0.2-0.7 and recovery over hundreds of ms in cortical synapses | Tsodyks and Markram 1997; Abbott et al. 1997; Zucker and Regehr 2002 |
| firing rates | 1.9-3.6 Hz per unit recorded, 0.7-2.4 Hz exogenous | 0.1-10 Hz in cortical cultures and cortex | Wagenaar, Pine and Potter 2006 |
| network-state level | regimes of mean 0.45-1.1 s, or log-OU with correlation time 1.2-1.5 s; log-sd 0.55-0.7 | up / down and network states lasting 0.2-2 s | Sanchez-Vives and McCormick 2000 |
| within-block shape | quadratic, at most 1.40-fold per 10 s | slow drift within a 2-min recording sweep | |
| artifact gaps | 0.5-3 s, 5-10 % of the recording time, independent of the spikes | blanking of stimulation and motion artifacts | |

Idealisations, all stated: linear summation of evoked input, presynaptic depression shared by all targets,
independent levels per unit, a complete record outside artifacts, and no synaptic delay (the filter decreases from
0 ms instead of rising after the 1-2 ms synaptic and conduction delay; this shifts each response by about 1-2 ms,
far below the 100-ms support, and changes neither the coupling counts nor the evoked shares).

**Expert time: about 20 hours** for a statistician who fits Hawkes processes by EM: diagnostics showing that the
evoked output depends on the firing neuron's recent history and that rho > 1 is admissible (3 h), a flexible
efficacy model anchored on the 500-ms rule (4 h), the hidden level by forward-backward (5 h), validation on
simulations of the stated class and its edges (6 h), speed-up to the 600-s limit (2 h).

## Reference solution

`solution/estimate.py`: EM for the stated model. Latent: each spike's parent and, per
(block, neuron), the level path, a hidden Markov jump process (fresh lognormal draw at the block start and at
Poisson times; switching rate and log-sd re-estimated) integrated out by forward-backward on a 50-ms, 41-point
log-level grid; a 24-bin within-block profile per neuron. Efficacy: a table per neuron over history classes of the
neuron's recorded spikes in the preceding 500 ms (none: efficacy 1 exactly, the stated fact that pins $ A $;
an artifact overlapping the window: free; otherwise spike count 1, 2, 3, 4+ by the latest spike's age 0-25,
25-75, 75-150, 150-300, 300-500 ms: free). M-step: the profile, level law, exact truncated-Lomax parameters per
neuron from a weighted lag histogram, and closed-form coordinate ascent for ($ A $, efficacy table); rho is never
constrained; entries below 0.01 are reported as 0 (Identifiability). Approximations: spikes inside artifacts are
not imputed and one efficacy value per history class; the AR-level variant and the comparator, which approximate
differently, agree within the tolerances. 214-222 s on the largest hidden files alone in the agent image (2 CPUs; limit 600 s).
`solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 11-13 development, 101-106 hidden), simulated in time order with a
heap so every spike's efficacy is computed from its neuron's realised history and every spike carries its cause.
Background `L_i(t) m_i s_i(tau)`: `m` 0.7-2.4 Hz, quadratic within-block shape (10-s max/min at most 1.397),
level with log-sd 0.55-0.7: lognormal Markov jump (mean regime 450-1100 ms) on seven datasets, log-Ornstein-Uhlenbeck
(Gaussian AR(1) of log L on a 10-ms grid, correlation time 1200 / 1500 ms) on hidden_3 and hidden_5. Kernels: truncated Lomax on [0, 100] ms, `c` 1-5 ms,
`gamma` 1-2. Efficacy forms (one per dataset, parameters per neuron): resource (`U` 0.35-0.6, linear recovery
`T` 220-480 ms), age factors (`U` 0.3-0.55, `T` 250-480 ms), count (`kappa` 0.4-1.0, window 200-480 ms). Hidden
`A`: diagonal-dominant, block, feed-forward with zeros, cyclic; rho(A) 0.62-1.25. Artifacts: 0.5-3 s, 5-10 % of the
recording time, at least 1 s from block edges, independent of the spikes. Truth: the generating `A`, its spectral radius, the realised evoked share
of the recorded spikes. Times rounded to 0.001 ms. Ranges per dataset: `solution/evidence/facts.txt`.

## Verification

The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the limits the instruction states (600 s per run, 2 CPUs, 4096 MB, 10240 MB of
disk), enforced in `tests/` (`_sandbox`, `_Limits`, `test_run_limits`). Isolation is the repository's current
verifier template: seccomp no-network filter (`test_graded_offline`), package allowlist (`test_package_allowlist`),
no pipes, output used only on exit status 0, every runner process, file and IPC object removed before and after
each run, a root-only reward directory with a protected zero. `_contract` checks exactly the keys
`coupling_matrix` (3 x 3) and `evoked_fraction` (3), each key once, JSON numbers parsed exactly, finite,
non-negative, fractions in [0, 1]. Then every matrix entry within `TOL_A`, the spectral radius recomputed from the
submitted matrix within `TOL_RHO` and every fraction within `TOL_F` (absolute): 13 accuracy checks per file,
reward 1 only if every check of every file passes. Per-dataset errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in time order, so every spike carries its
cause and its efficacy: `A` is a generating parameter, its spectral radius is computed from it, the fractions are
realised shares of the recorded spikes. Nothing is fitted. Inside the verifier image `python3
/tests/generate_data.py /tmp/regen` reproduces every hidden file, `ground_truth.json` and the development files
byte for byte (`solution/evidence/validation.txt`).

**Tolerances.** `TOL_A = 0.075`, `TOL_RHO = 0.070`, `TOL_F = 0.020`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over 30 fits: the reference and the structurally
independent comparator on the six shipped hidden files and on a fresh realisation of each hidden specification
(seed + 1000), and the AR-level variant on the shipped files. Worst errors 0.0593 (matrix entry, reference, fresh
hidden_2, an age-factor set with rho(A) = 1.04), 0.0559 (spectral radius, reference, fresh hidden_4, rho(A) =
1.25), 0.0131 (fraction, comparator, fresh hidden_3): 1.25 x 0.0593 = 0.0741 -> 0.075, 1.25 x 0.0559 = 0.0699 ->
0.070, 1.25 x 0.0131 = 0.0164 -> 0.020. On the shipped files the reference's worst errors are 0.044 / 0.024 / 0.006
(`solution/evidence/calibration_table.txt`).

**Identifiability.** The stated class: linear summation of evoked input with the truncated power law
of the stated ranges ($ 1 \le c_j \le 5 $ ms, $ 1 \le \gamma_j \le 2 $, zero beyond 100 ms); a presynaptic
efficacy that is a deterministic function of the firing neuron's own earlier spikes in the block, equal to 1 after
500 ms of silence, never raised by an extra earlier spike and non-decreasing between spikes; a background of a
block-repeating quadratic shape (10-s max/min at most 1.5; generated at most 1.397) times an exogenous level with one
law per dataset, independent between neurons and blocks, standard deviation at most 0.9 times its mean (generated at
most 0.80), with $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/420 $ (Markov
jump regimes of mean 450-1100 ms, and log-Ornstein-Uhlenbeck levels of correlation time 1200 / 1500 ms on hidden_3
and hidden_5, satisfy it for every u; `facts.txt`). Three facts separate the mechanisms. (i) The 500-ms rule
anchors the scale of $ A $: a spike whose neuron was silent for 500 ms has efficacy exactly 1, and these are 19-27 %
of each neuron's recorded spikes on every hidden file (1,389-1,887 per neuron), so $ A[:, j] $ is the evoked output
of those spikes; without the rule only $ A \bar e $ would be identified. (ii) Every other efficacy multiplies a
whole column (presynaptic, the same for all targets), so it is estimated from the evoked output of spikes with the
same history class, against the anchored column. (iii) Beyond 100 ms spikes are correlated only through multi-generation cascades and the level;
the level is independent between neurons and cannot decorrelate faster than $ u/420 $, so it cannot reproduce the
kernel's millisecond-scale excess. Class-edge attack
(`edge_specs.py`, `edge_stress.txt`): edge_1 has the deepest, slowest depression (U up to 0.9, recovery 470-499 ms,
efficacy 1 only just after 500 ms of silence), c and gamma at both bounds, the level correlation at the bound and
rho(A) = 1.29; edge_2 has an efficacy form the generator never uses (only the latest spike matters), a feed-forward
$ A $ with zeros and the level at the bound. Reference 0.041 / 0.010 / 0.004 and 0.022 / 0.015 / 0.006, comparator
0.033 / 0.014 / 0.006 and 0.057 / 0.034 / 0.004. Approximation in the reported matrix: entries below 0.01 are reported
as 0 (all estimators but GPT-6's smoother). EM keeps every entry positive, and in a non-normal (feed-forward) matrix
spurious reverse entries of 0.003 lift the spectral radius by about 0.03 (measured on the v1.0 edge_2 set: +0.056
without the rule, +0.023 with it).

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image
(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256
identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0 (744 s with the laptop
fully loaded by other fits). Five verifier runs on that identical oracle artifact: reward 1 each (28 of 28
checks), identical pytest outcomes and byte-identical `diagnostics.json` (1305 to 2786 s per session of six
datasets while other containers and fits shared the laptop). Alone on the idle laptop the reference takes 214 s
and 222 s on the two largest hidden files (limit 600 s per file). Errors on the hidden files: at most 0.044
(matrix entry), 0.024 (spectral radius), 0.006 (fraction). Reward fault probes: a test module that fails to import,
the test-session backstop (shortened to 20 s), SIGTERM and SIGKILL of the verifier during the first estimator run
all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok, crash, missing and invalid
output, timeout, CPU, memory and disk limits). Regeneration inside the verifier image reproduces every hidden and
development file and `ground_truth.json` byte for byte. All controls below were graded on this final version.

**Controls** (science controls and correct alternatives computed once outside the verifier by the scripts in
`solution/evidence/`, graded in the verifier image by replaying their stored outputs, keyed by the SHA-256 of
`spikes.csv`; baselines, exploits and probes run live; `control_results.json`). The comparator shares the reference's
data handling, kernel family and EM skeleton (both maximise the stated likelihood) but differs in both latent models:
its efficacy is log-linear in the ages and number of the neuron's earlier spikes (fitted by Newton steps), not a
class table, and its level is a log-Gaussian AR(1) with a full transition matrix (Baum-Welch on a 31-point grid),
not a Markov jump process:

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 28 |
| `independent` | comparator (`variants.py`, product-form efficacy over the ages of the earlier spikes with a count term, log-AR(1) level, full-matrix forward-backward) | 1 | 1 | 0 of 28 |
| `ar_level` | second correct alternative (`variants.py`): the reference's efficacy table with a log-AR(1) level | 1 | 1 | 0 of 28 |
| `noeff` | every efficacy 1: a linear Hawkes EM with the hidden level handled exactly | 0 | 0 | 12 of 28 |
| `rho_capped` | the reference's own fit projected to spectral radius 0.99 (stationarity constraint) | 0 | 0 | 5 of 28 |
| `tm` | Tsodyks-Markram depression with exponential recovery fitted in place of the efficacy table | 0 | 0 | 1 of 28 |
| `renewal` | efficacy a function of the time since the neuron's latest spike only | 0 | 0 | 4 of 28 |
| `nolevel` | no network-state level (within-block profile only), rest exact | 0 | 0 | 2 of 28 |
| `smoother_diag` | GPT-6's pooled level smoother (linear Hawkes), its own width diagnostic | 0 | 0 | 12 of 28 |
| `smoother_s2` | GPT-6's pooled level smoother, Gaussian width 240 ms | 0 | 0 | 12 of 28 |
| `smoother_s8` | GPT-6's pooled level smoother, Gaussian width 960 ms | 0 | 0 | 13 of 28 |
| `nop` | no program | 0 | 0 | 25 of 28 |
| `poisson_only` | no evoked spikes ($ A = 0 $, $ f = 0 $) | 0 | 0 | 18 of 28 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 17 of 28 |
| `permuted` | another hidden dataset's reference answer | 0 | 0 | 18 of 28 |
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

Two correct methods that differ from the oracle score 1 (graded by replay): the comparator and the AR-level
variant. Every control that omits a crux scores 0 (worst check / tolerance per hidden file, `control_margins.txt`):
`noeff` 2.7 to 8.4 and GPT-6's smoother 2.6 to 8.4 on all six files at every width, `rho_capped` 3.7, 1.6 and 1.1
on the three supercritical files, `nolevel` 2.9 and 1.5 on two files (0.33 to 0.69 on the others). The two
depression-form shortcuts score 0 only narrowly (`tm` 1.15 on one file, `renewal` 1.22 and 1.45 on two; 0.28 to
0.67 on the rest), which is why the depression form is not claimed as a crux (Difficulty, item 3). Stated plainly:
an agent that models depression flexibly, never constrains rho and handles the level can pass.

References: Fetz, E. E. and Gustafsson, B. (1983). Relation between shapes of post-synaptic potentials and changes in
firing probability of cat motoneurones. Journal of Physiology 341, 387-410. Sanchez-Vives, M. V. and McCormick, D. A.
(2000). Cellular and network mechanisms of rhythmic recurrent activity in neocortex. Nature Neuroscience 3(10),
1027-1034. Zucker, R. S. and Regehr, W. G. (2002). Short-term synaptic plasticity. Annual Review of Physiology 64,
355-405. Eytan, D. and Marom, S. (2006). Dynamics and effective topology underlying synchronization in networks of
cortical neurons. Journal of Neuroscience 26(33), 8465-8476. Wagenaar, D. A., Pine, J. and Potter, S. M. (2006). An
extremely rich repertoire of bursting patterns during the development of cortical cultures. BMC Neuroscience 7,
11. Ostojic, S., Brunel, N. and Hakim, V. (2009). How connectivity, background activity, and synaptic properties
shape the cross-correlation between spike trains. Journal of Neuroscience 29(33), 10234-10253. Further: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Dempster, A. P., Laird, N. M. and Rubin, D. B. (1977). Maximum likelihood from incomplete data via the
EM algorithm. Journal of the Royal Statistical Society B 39(1), 1-38. Rabiner, L. R. (1989). A tutorial on hidden
Markov models and selected applications in speech recognition. Proceedings of the IEEE 77(2), 257-286. Tsodyks, M.
V. and Markram, H. (1997). The neural code between neocortical pyramidal neurons depends on neurotransmitter release
probability. Proceedings of the National Academy of Sciences 94(2), 719-723. Abbott, L. F., Varela, J. A., Sen, K.
and Nelson, S. B. (1997). Synaptic depression and cortical gain control. Science 275(5297), 220-224. Daley, D. J.
and Vere-Jones, D. (2003). An Introduction to the Theory of Point Processes, Vol. I. Springer. Truccolo, W., Eden,
U. T., Fellows, M. R., Donoghue, J. P. and Brown, E. N. (2005). A point process framework for relating neural
spiking activity to spiking history, neural ensemble, and extrinsic covariate effects. Journal of
Neurophysiology 93(2), 1074-1089. Levina, A., Herrmann, J. M. and Geisel, T. (2007). Dynamical synapses causing
self-organized criticality in neural networks. Nature Physics 3(12), 857-860. Pernice, V., Staude, B., Cardanobile,
S. and Rotter, S. (2011). How structure determines correlations in neuronal networks. PLoS Computational Biology
7(5), e1002059.

Not run (author's decision): blind / model trials (difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
