# depressing-synapse-coupling

Write an estimator that recovers the resting coupling matrix (synaptic efficacy 1, full excitability), its spectral
radius and the evoked fractions of three neurons from spike trains recorded in blocks with artifact gaps, where every
spike's evoked output is scaled by short-term synaptic depression of unstated form, neurons are refractory after
their own spikes, and the background carries a randomly varying level of unstated form.

## Difficulty

How strongly neurons drive each other is read off a mutually exciting (Hawkes) point-process model of their spike
times (Truccolo et al. 2005; Pernice et al. 2011): the coupling matrix, its spectral radius (how close the circuit is
to runaway activity) and the share of spikes evoked by other spikes. The model here is that multivariate Hawkes
process with an alpha-function transmission filter after a 2-4 ms latency, refractoriness, a hidden background
level, recording blocks and artifact gaps in which spikes continue unseen, plus one mechanism every cortical synapse
has: **short-term depression** (Tsodyks and Markram 1997; Abbott et al. 1997). A spike drains its synapses, so a
spike that follows its neuron's own recent spikes evokes fewer spikes; the efficacy recovers within 500 ms.

1. **Depression turns the linear model's answer into a different quantity (crux, default attractor).** The scored
   matrix is the *resting* coupling (efficacy 1). A linear Hawkes fit, however well the level and the refractoriness
   are handled, estimates the activity-weighted coupling $ A \bar e $ (mean efficacy at the spikes 0.50-0.81 here),
   and its fitted matrix looks plausible and subcritical; nothing in the fitted model itself flags the problem.
   A linear Hawkes EM with the level and the refractoriness handled exactly (`noeff`) reads rho 0.17 to 0.48
   too low on the six hidden files (fitted radius 0.45-0.77; 2.6 to 7.3 times the tolerance), and GPT-6's
   pooled smoother 0.22 to 0.60 (3.4 to 9.3 times) at every width tried.
2. **The resting network may be supercritical (a hidden-constraint trap).** Depressing synapses keep a network
   stable whose resting radius exceeds 1 (Levina, Herrmann and Geisel 2007); three hidden sets have rho(A) = 1.04 to
   1.25, reached through the cross-coupling (41-68 % of their coupling is off the diagonal), while the
   activity-weighted radius is 0.64-0.78. The habitual stationarity constraint of Hawkes fitting, rho < 1, is wrong
   here: the reference's own fit projected to rho = 0.99 (`rho_capped`) fails hidden_4 and
   hidden_6 (4.0 and 1.7 times the tolerance); on hidden_2 (rho(A) = 1.04) the cap stays within it.
3. **The depression form is not given (not counted as a crux).** Only its class is stated (a deterministic function
   of the neuron's own earlier spikes, recorded or not; 1 after 500 ms of silence; monotone in the history and in
   time). The hidden sets use three forms (Tsodyks-Markram resource with linear recovery, per-spike age factors, a
   spike-count divisive law). The textbook parametric default, Tsodyks-Markram with exponential recovery (`tm`), and an efficacy
   indexed by the time since the latest spike only (`renewal`) read rho slightly too high on every hidden file
   (+0.02 to +0.08 and +0.004 to +0.075) and each fails 1 of 6 files (1.21 and 1.16 times the tolerance): they
   score 0 only narrowly, so the form alone is not claimed as a barrier; an agent with a reasonable flexible
   depression model can get it right. The barrier is items 1, 2 and 4. The identifying fact is the 500-ms rule: on the hidden
   files 21-32 % of each neuron's spikes carry efficacy exactly 1 and pin $ A $; every other efficacy is a nuisance to be modelled flexibly.
4. **Hidden persistent background level.** The background varies with a per-neuron level of unstated form (Markov jump
   regimes of mean 0.45-0.9 s on four hidden files, a log-Ornstein-Uhlenbeck level on two); dropping it (`nolevel`) fails
   2 of 6 files (1.67 and 1.31 times the tolerance, both through the evoked fractions): the weakest of the three.

**Physical premise.** Three spike-sorted neurons (single units) of a very sparse dissociated cortical culture on a
multi-electrode array (20-kHz sampling), with coupling from absent to strong. Denser cultures are dominated by
globally synchronized network bursts; the very sparsest are not (Wagenaar, Pine and Potter 2006: "Except for the
very sparsest cultures, all cultures exhibited globally synchronized bursts"), and outside network bursts cultures
fire short cascades of a few spikes (Pasquale et al. 2008). The recorded blocks contain no network-wide bursts
(cascades, runs of spikes of any neuron with gaps of at most 20 ms, hold 1.7-3.0 spikes on average and at most 17).
Recurrent excitation and short-term depression shape the cascades (Levina, Herrmann and Geisel 2007). The three
units are taken as excitatory (pyramidal-like) neurons. $ A $ is the effective
coupling of a point-process model of the three recorded neurons (Truccolo et al. 2005; Pernice et al. 2011): the
expected output of a spike through its direct synapses and through unrecorded neurons of the culture, not a
single-synapse transmission probability. Every generator effect against its real-world range:

| Effect | Generated | Real-world range | Source |
|---|---|---|---|
| spike-transmission filter $ g_j $ | alpha function (Rall 1967) after a latency of 2-4 ms (zero before it), time constant 1.5-6 ms: peak 3.5-10 ms after the presynaptic spike, half-width 3.7-14.7 ms, more than 99.5 % of the mass within 50 ms | monosynaptic latency 1-4 ms (chemical synapse plus axonal conduction); functional transmission delays in cortical cultures a few to about 10 ms; EPSP-shaped spike transmission in the high-noise regime | Fetz and Gustafsson 1983; Barthó et al. 2004; Ito et al. 2014 (organotypic cultures); Ostojic, Brunel and Hakim 2009 |
| refractoriness | excitability 0 for 2 ms after a unit's own spike, rising linearly to 1 at 5 ms; 5.5-11.4 % of candidate spikes removed; minimum recorded interval 2.0 ms | absolute refractory period about 1-2 ms, relative refractory period a few ms | Berry and Meister 1998 (retina) |
| cross-coupling $ A[i][j] $, $ i \ne j $ | 0-0.75 expected spikes per presynaptic spike at rest (effective coupling); activity-weighted $ A[i][j] \bar e_j $ at most 0.48 (hidden_6), at most 0.23 on the other hidden sets | monosynaptic spike transmission between single pairs typically a few percent per presynaptic spike in vivo; effective coupling adds drive relayed through unrecorded neurons; the direct part rests on strong unitary connections: sparse cultures form stronger connections between recorded pairs than dense ones (hippocampal cultures) | Barthó et al. 2004; English et al. 2017; Pernice et al. 2011; Ivenshitz and Segal 2010; Biffi et al. 2013 |
| self-coupling $ A[i][i] $ | 0.20-0.75 (0.80 on a class-edge stress set); filter median delay 4.5-14 ms; own-spike intervals: 4-9 % below 5 ms, 17-31 % below 10 ms | intrinsically bursting cortical cells fire 2-5 spikes at 150-300 Hz after an afterdepolarisation; recurrent and autaptic re-excitation follows at synaptic delays (the slower generated self-delays); autapses are common in cultured neurons | Connors and Gutnick 1990; Bekkers and Stevens 1991 |
| resting radius | 0.45-1.25 at efficacy 1 (0.62-1.25 on the hidden sets); 0.26-0.78 activity-weighted | near- or super-threshold networks stabilised by depression | Levina, Herrmann and Geisel 2007 |
| depression | mean efficacy at the spikes 0.50-0.81; release fraction 0.3-0.6 per spike; recovery complete within 500 ms of silence: a single spike's deficit refills linearly in 77-288 ms (resource form; a fully drained resource in its $ T $ of 220-480 ms) or 250-480 ms (age factors), or returns in one step at the end of the count window (200-480 ms) | utilisation 0.2-0.7; exponential recovery with a time constant of about 0.4-0.8 s for the fast component (half-time about 0.26-0.55 s) and slower components of seconds; recovery accelerates with activity through calcium-dependent replenishment (non-cortical synapses) | Tsodyks and Markram 1997; Varela et al. 1997; Abbott et al. 1997; Zucker and Regehr 2002; Dittman and Regehr 1998 and Wang and Kaczmarek 1998 (non-cortical) |
| firing rates | 1.9-3.4 Hz per unit recorded, 0.7-2.4 Hz exogenous | 0.1-10 Hz in cortical cultures | Wagenaar, Pine and Potter 2006 |
| background level (per neuron) | regimes of mean 0.45-1.1 s, or log-OU with correlation time 1.2-1.5 s; log-sd 0.55-0.7, standard deviation at most 0.80 times the mean | slowly varying spontaneous drive (input from unrecorded neurons, intrinsic spontaneous firing); intermittent fluctuations of single cultured cortical neurons over seconds and longer | Gal et al. 2010 |
| within-block shape | quadratic, at most 1.40-fold per 10 s | slow drift within a 2-min recording sweep | |
| artifact gaps | 0.5-3 s, 5.0-10.1 % of the recording time, at least 1 s from block edges, independent of the spikes | amplifier saturation and recovery after electrical-noise or baseline excursions | |
| time stamps | multiples of 0.05 ms | 20-kHz multi-electrode-array sampling | |

Idealisations, all stated in the instruction: linear summation of evoked input; one transmission filter per
presynaptic unit for all its targets including itself (an autaptic or intrinsic burst spike lacks the axonal part
of the latency); presynaptic depression shared by all targets, which holds for synapses of pyramidal neurons onto
excitatory targets (they depress; Tsodyks and Markram 1997; Markram, Wang and Tsodyks 1998) and for the self term
reads as a burst propensity that falls with recent firing; a piecewise-linear
refractory recovery with no after-hyperpolarisation beyond 5 ms; recovery from depression complete within 500 ms,
which the stated 500-ms rule needs: it is faster than the cited cortical fits (a single spike's deficit is half
refilled after 38-144 ms in the resource form and 125-240 ms with age factors, against about 260-550 ms for the fast
component) and linear rather than exponential; the count form recovers in one step at the end of its window (its
time-integrated deficit after one spike equals that of an exponential recovery of utilisation
$ \kappa/(1+\kappa) $ = 0.29-0.5 with time constant $ W $ = 200-480 ms); slow components with time constants of
seconds average over tens of spikes at 1.9-3.4 Hz, act as a nearly constant factor and are read as part of the
resting efficacy 1; drive relayed through
unrecorded neurons shares the presynaptic neuron's filter (a relay adds a few ms, within the generated half-widths); background levels independent per neuron (in cultures part of the slow
fluctuation is shared); the level scales the background only (an intrinsic gain fluctuation would also scale the
evoked term); a complete record outside artifacts.

**Expert time: about 22 hours** for a statistician who fits Hawkes processes by EM: diagnostics showing that the
evoked output depends on the firing neuron's recent history and that rho > 1 is admissible (3 h), a flexible
efficacy model anchored on the 500-ms rule (4 h), the transmission latency (a support-boundary parameter EM does not
move by itself) and the refractory compensator (3 h), the hidden level by forward-backward (5 h), validation on
simulations of the stated class and its edges (5 h), speed-up to the 600-s limit (2 h).

## Reference solution

`solution/estimate.py`: EM for the stated model. Latent: each spike's parent and, per (block, neuron), the level
path, a hidden Markov jump process (fresh lognormal draw at the block start and at Poisson times; switching rate and
log-sd re-estimated) integrated out by forward-backward on a 50-ms, 41-point log-level grid; a 24-bin within-block
profile per neuron. Efficacy: a table per neuron over history classes of the neuron's recorded spikes in the
preceding 500 ms (none: efficacy 1 exactly, the stated fact that pins $ A $; an artifact overlapping the window:
free; otherwise spike count 1, 2, 3, 4+ by the latest spike's age 0-25, 25-75, 75-150, 150-300, 300-500 ms: free).
Refractoriness cancels in the parent responsibilities and the level posterior and enters the compensator exactly: a
per-neuron background exposure without each neuron's recovery windows, and the evoked mass that falls into every
neuron's recovery windows (including a spike's own self term), by quadrature over the pair lists. The filter
parameters (latency, time constant) are updated by maximising the observed-data likelihood (a lag-histogram M-step
cannot move a latency below lags that already carry zero weight); closed-form coordinate ascent for ($ A $, efficacy
table); rho is never constrained; entries below 0.01 are reported as 0 (Identifiability). Approximations: spikes
inside artifacts are not imputed (nor their recovery windows), one efficacy value per history class; the AR-level
variant and the comparator, which approximate differently, agree within the tolerances. 114-142 s on the two largest hidden files alone in the agent image (2 CPUs;
limit 600 s per file).
`solution/solve.sh` installs it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 11-13 development, 101-106 hidden), simulated in time order with a
heap so every spike's efficacy is computed from its neuron's realised history and every spike carries its cause;
refractoriness by exact thinning (a candidate spike is kept with probability $ h $). Background `L_i(t) m_i s_i(tau)`:
`m` 0.7-2.4 Hz, quadratic within-block shape (10-s max/min at most 1.397), level with log-sd 0.55-0.7: lognormal
Markov jump (mean regime 450-1100 ms) on seven datasets, log-Ornstein-Uhlenbeck (Gaussian AR(1) of log L on a 10-ms
grid, correlation time 1200 / 1500 ms) on hidden_3 and hidden_5. Filters: latency 2-4 ms, time constant 1.5-6 ms.
Efficacy forms (one per dataset, parameters per neuron): resource (`U` 0.35-0.6, linear recovery `T` 220-480 ms),
age factors (`U` 0.3-0.55, `T` 250-480 ms), count (`kappa` 0.4-1.0, window 200-480 ms). Hidden `A`: self-coupling
0.20-0.75, block, feed-forward with zeros, cyclic, and network-coupled supercritical sets; rho(A) 0.62-1.25.
Artifacts: 0.5-3 s, 5.0-10.1 % of the recording time, at least 1 s from block edges, independent of the spikes. Truth:
the generating `A`, its spectral radius, the realised evoked share of the recorded spikes. Times sampled at 20 kHz
(multiples of 0.05 ms). Ranges per dataset: `solution/evidence/facts.txt`.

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

**Tolerances.** `TOL_A = 0.075`, `TOL_RHO = 0.065`, `TOL_F = 0.015`. Rule: the smallest multiple of 0.005 at least
1.25 times the worst absolute error of the correct methods over 30 fits: the reference and the structurally
independent comparator on the six shipped hidden files and on a fresh realisation of each hidden specification
(seed + 1000), and the AR-level variant on the shipped files. Worst errors 0.0592 (matrix entry, reference, fresh
hidden_4, rho(A) = 1.25), 0.0491 (spectral radius, reference, fresh hidden_1), 0.0106 (fraction, comparator,
fresh hidden_5): 1.25 x 0.0592 = 0.0740 -> 0.075, 1.25 x 0.0491 = 0.0614 -> 0.065, 1.25 x 0.0106 = 0.0133 -> 0.015.
On the shipped files the reference's worst errors are 0.042 / 0.017 / 0.005 (`solution/evidence/calibration_table.txt`).

**Identifiability.** The stated class: linear summation of evoked input with the alpha-function filter of the
stated ranges ($ 2 \le d_j \le 4 $ ms latency, $ 1.5 \le \tau_j \le 6 $ ms, zero outside $ [d_j, 100] $ ms), multiplied by the stated
excitability (0 for 2 ms after a neuron's own spike, linear to 1 at 5 ms); a presynaptic efficacy that is a
deterministic function of the firing neuron's own earlier spikes in the block, equal to 1 after 500 ms of silence,
never raised by an extra earlier spike and non-decreasing between spikes; a background of a block-repeating
quadratic shape (10-s max/min at most 1.5; generated at most 1.397) times an exogenous background level with one
law per dataset, independent between neurons and blocks, standard deviation at most 0.9 times its mean (generated
at most 0.80), with $ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/420 $ (Markov jump regimes of mean 450-1100 ms, and
log-Ornstein-Uhlenbeck levels of correlation time 1200 / 1500 ms on hidden_3 and hidden_5, satisfy it for every u;
`facts.txt`). Four facts separate the mechanisms. (i) The 500-ms rule anchors the scale of $ A $: a spike whose
neuron was silent for 500 ms has efficacy exactly 1, and these are 21-32 % of each neuron's recorded spikes on
every hidden file (1,585-1,861 per neuron), so $ A[:, j] $ is the evoked output of those spikes; without the rule
only $ A \bar e $ would be identified. (ii) Every other efficacy multiplies a whole column (presynaptic, the same
for all targets), so it is estimated from the evoked output of spikes with the same history class, against the
anchored column. (iii) Refractoriness is a known function of each neuron's own recorded history (except after
spikes hidden in artifacts): it removes the evoked mass that falls into the target's recovery window, which the
compensator accounts for exactly, and it cannot mimic coupling because it only lowers intensities. (iv) Beyond
100 ms spikes are correlated only through multi-generation cascades and the level; the level is independent
between neurons and cannot decorrelate faster than $ u/420 $, so it cannot reproduce the filter's millisecond-scale
excess. Class-edge attack (`edge_specs.py`, `edge_stress.txt`): edge_1 has the deepest, slowest depression (U up to
0.9, recovery 470-499 ms, efficacy 1 only just after 500 ms of silence), latency and time constant at both bounds,
self-coupling 0.8 (above every graded set), the level correlation at the bound and rho(A) = 1.17; edge_2 has an efficacy form
the generator never uses (only the latest spike matters), a feed-forward $ A $ with zeros, latency and time
constant at both bounds and the level at the bound. Reference 0.047 / 0.004 / 0.007 and 0.031 / 0.023 / 0.004, comparator
0.032 / 0.014 / 0.006 and 0.020 / 0.001 / 0.004 (all inside the tolerances). Approximation in the reported matrix: entries below
0.01 are reported as 0 (all estimators but GPT-6's smoother); EM keeps every entry positive, and in a non-normal
(feed-forward) matrix spurious reverse entries of 0.003 lift the spectral radius by about 0.03 (measured during
development).

**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image
(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256
identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0. Five verifier runs on
that identical oracle artifact: reward 1 each (28 of 28 checks), identical pytest outcomes and byte-identical
`diagnostics.json` (862 to 1106 s per session of six datasets with two sessions at once). Alone in the agent image
the reference takes 114 s and 142 s on the two largest hidden files (limit 600 s per file). Reward fault probes: a
test module that fails to import, the test-session backstop (shortened to 20 s), SIGTERM and SIGKILL of the verifier
during the first estimator run all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok,
crash, missing and invalid output, timeout, CPU, memory and disk limits). Regeneration inside the verifier image
reproduces every hidden and development file and `ground_truth.json` byte for byte. All controls below were graded
on this final version.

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
| `rho_capped` | the reference's own fit projected to spectral radius 0.99 (stationarity constraint) | 0 | 0 | 4 of 28 |
| `tm` | Tsodyks-Markram depression with exponential recovery fitted in place of the efficacy table | 0 | 0 | 1 of 28 |
| `renewal` | efficacy a function of the time since the neuron's latest spike only | 0 | 0 | 1 of 28 |
| `nolevel` | no background level (within-block profile only), rest exact | 0 | 0 | 2 of 28 |
| `smoother_diag` | GPT-6's pooled level smoother (linear Hawkes), its own width diagnostic | 0 | 0 | 12 of 28 |
| `smoother_s2` | GPT-6's pooled level smoother, Gaussian width 240 ms | 0 | 0 | 12 of 28 |
| `smoother_s8` | GPT-6's pooled level smoother, Gaussian width 960 ms | 0 | 0 | 13 of 28 |
| `nop` | no program | 0 | 0 | 25 of 28 |
| `poisson_only` | no evoked spikes ($ A = 0 $, $ f = 0 $) | 0 | 0 | 18 of 28 |
| `fixed_answer` | one answer everywhere (the reference's estimate of development dataset 1) | 0 | 0 | 18 of 28 |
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
`noeff` 2.6 to 7.3 and GPT-6's smoother 3.4 to 9.3 on all six files at every width, `rho_capped` 4.0 and 1.7 on the
two most supercritical files (0.78 on hidden_2), `nolevel` 1.67 and 1.31 on two files (0.43 to 0.89 on the others).
The two depression-form shortcuts score 0 only narrowly (`tm` 1.21 and `renewal` 1.16, each on one file; 0.17 to
0.97 on the rest), which is why the depression form is not claimed as a crux (Difficulty, item 3). Stated plainly:
an agent that models depression flexibly, the latency and the refractoriness, never constrains rho and handles the
level can pass.

References: Fetz, E. E. and Gustafsson, B. (1983). Relation between shapes of post-synaptic potentials and changes in
firing probability of cat motoneurones. Journal of Physiology 341, 387-410. Zucker, R. S. and Regehr, W. G. (2002). Short-term synaptic plasticity. Annual Review of Physiology 64,
355-405. Markram, H., Wang, Y. and Tsodyks, M. (1998). Differential signaling via the same axon of neocortical
pyramidal neurons. Proceedings of the National Academy of Sciences 95(9), 5323-5328. Wagenaar, D. A., Pine, J. and Potter, S. M. (2006). An
extremely rich repertoire of bursting patterns during the development of cortical cultures. BMC Neuroscience 7,
11. Ostojic, S., Brunel, N. and Hakim, V. (2009). How connectivity, background activity, and synaptic properties
shape the cross-correlation between spike trains. Journal of Neuroscience 29(33), 10234-10253. Barthó, P., Hirase, H., Monconduit, L., Zugaro, M., Harris, K. D. and Buzsáki, G. (2004). Characterization of
neocortical principal cells and interneurons by network interactions and extracellular features. Journal of
Neurophysiology 92(1), 600-608. Berry, M. J. and Meister, M. (1998). Refractoriness and neural precision. Journal of
Neuroscience 18(6), 2200-2211. Connors, B. W. and Gutnick, M. J. (1990). Intrinsic firing patterns of diverse
neocortical neurons. Trends in Neurosciences 13(3), 99-104. Bekkers, J. M. and Stevens, C. F. (1991). Excitatory and inhibitory autaptic
currents in isolated hippocampal neurons maintained in cell culture. PNAS 88(17), 7834-7838. Varela, J. A., Sen,
K., Gibson, J., Fost, J., Abbott, L. F. and Nelson, S. B. (1997). A quantitative description of short-term
plasticity at excitatory synapses in layer 2/3 of rat primary visual cortex. Journal of Neuroscience 17(20),
7926-7940. Pasquale, V., Massobrio, P., Bologna, L. L., Chiappalone, M. and Martinoia, S. (2008). Self-organization
and neuronal avalanches in networks of dissociated cortical neurons. Neuroscience 153(4), 1354-1369. Gal, A.,
Eytan, D., Wallach, A., Sandler, M., Schiller, J. and Marom, S. (2010). Dynamics of excitability over extended
timescales in cultured cortical neurons. Journal of Neuroscience 30(48), 16332-16342. Ito, S., Yeh, F.-C., Hiolski,
E., Rydygier, P., Gunning, D. E., Hottowy, P., Timme, N., Litke, A. M. and Beggs, J. M. (2014). Large-scale,
high-resolution multielectrode-array recording depicts functional network differences of cortical and hippocampal
cultures. PLoS ONE 9(8), e105324. Rall, W. (1967). Distinguishing theoretical synaptic potentials computed for
different soma-dendritic distributions of synaptic input. Journal of Neurophysiology 30(5), 1138-1168. English, D. F., McKenzie, S., Evans, T., Kim, K., Yoon, E. and Buzsáki, G. (2017). Pyramidal cell-interneuron
circuit architecture and dynamics in hippocampal networks. Neuron 96(2), 505-520. Ivenshitz, M. and Segal, M.
(2010). Neuronal density determines network connectivity and spontaneous activity in cultured hippocampus. Journal
of Neurophysiology 104(2), 1052-1060. Biffi, E., Regalia, G., Menegon, A., Ferrigno, G. and Pedrocchi, A. (2013).
The influence of neuronal density and maturation on network activity of hippocampal cell cultures: a methodological
study. PLoS ONE 8(12), e83899. Dittman, J. S. and Regehr, W. G. (1998). Calcium dependence and recovery kinetics of
presynaptic depression at the climbing fiber to Purkinje cell synapse. Journal of Neuroscience 18(16), 6147-6162.
Wang, L.-Y. and Kaczmarek, L. K. (1998). High-frequency firing helps replenish the readily releasable pool of
synaptic vesicles. Nature 394(6691), 384-388. Further: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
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
