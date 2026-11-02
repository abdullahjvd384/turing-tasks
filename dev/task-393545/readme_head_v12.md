# depressing-synapse-coupling

Write an estimator that recovers the resting coupling matrix (synaptic efficacy 1, full excitability), its spectral
radius and the evoked fractions of three neurons from spike trains recorded in blocks with artifact gaps, where every
spike's evoked output is scaled by short-term synaptic depression of unstated form, neurons are refractory after
their own spikes, and the background carries a randomly varying network-state level of unstated form.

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
   NOEFF_TBD
2. **The resting network may be supercritical (a hidden-constraint trap).** Depressing synapses keep a network
   stable whose resting radius exceeds 1 (Levina, Herrmann and Geisel 2007); three hidden sets have rho(A) = 1.04 to
   1.25, reached through the cross-coupling (41-68 % of their coupling is off the diagonal), while the
   activity-weighted radius is 0.64-0.78. The habitual stationarity constraint of Hawkes fitting, rho < 1, is wrong
   here: RHOCAP_TBD
3. **The depression form is not given (not counted as a crux).** Only its class is stated (a deterministic function
   of the neuron's own earlier spikes, recorded or not; 1 after 500 ms of silence; monotone in the history and in
   time). The hidden sets use three forms (Tsodyks-Markram resource with linear recovery, per-spike age factors, a
   spike-count divisive law). FORM_TBD The identifying fact is the 500-ms rule: SILENT_TBD of each neuron's
   spikes carry efficacy exactly 1 and pin $ A $; every other efficacy is a nuisance to be modelled flexibly.
4. **Hidden persistent network-state level.** The background varies with a level of unstated form (Markov jump
   regimes of mean 0.45-1.1 s on four hidden files, a log-Ornstein-Uhlenbeck level on two); NOLEVEL_TBD

**Physical premise.** Three strongly coupled units of a dissociated cortical culture on a multi-electrode array
(20-kHz sampling). Such networks fire short burst cascades (neuronal avalanches) between and within network bursts;
recurrent excitation is strong and short-term depression limits the cascades (Beggs and Plenz 2003; Wagenaar, Pine
and Potter 2006; Eytan and Marom 2006). Every generator effect against its real-world range:

| Effect | Generated | Real-world range | Source |
|---|---|---|---|
| spike-transmission filter $ g_j $ | alpha function after a latency of 2-4 ms (zero before it), time constant 1.5-6 ms: peak 3.5-10 ms after the presynaptic spike, half-width 3.7-14.7 ms, more than 99.5 % of the mass within 50 ms | monosynaptic latency 1-4 ms (chemical synapse plus axonal conduction); spike-transmission delays in cortical cultures a few to about 15 ms; cross-correlogram peaks a few ms wide on a broader EPSP-time-course base | Fetz and Gustafsson 1983; Barthó et al. 2004; Ito et al. 2014; Ostojic, Brunel and Hakim 2009 |
| refractoriness | excitability 0 for 2 ms after a unit's own spike, rising linearly to 1 at 5 ms; 5.5-11.4 % of candidate spikes removed; minimum recorded interval 2.0 ms | absolute refractory period about 1-2 ms, relative refractory period a few ms | Berry and Meister 1998 |
| cross-coupling $ A[i][j] $, $ i \ne j $ | 0-0.75 expected spikes per presynaptic spike at rest; reduced in activity by depression | strong functional connections between units of mature cultures, which sustain repeated cascades | Eytan and Marom 2006; Ito et al. 2014 |
| self-coupling $ A[i][i] $ | 0.20-0.75 (0.80 on a class-edge stress set); own-spike intervals: 4-9 % below 5 ms, 17-31 % below 10 ms | intrinsically bursting and chattering cortical cells fire 2-5 spikes at 150-300 Hz after an afterdepolarisation; autapses are common in cultured neurons | Connors and Gutnick 1990; Gray and McCormick 1996; Bekkers and Stevens 1991 |
| resting radius | 0.62-1.25 at efficacy 1; 0.45-0.78 activity-weighted | near- or super-threshold networks stabilised by depression | Levina, Herrmann and Geisel 2007 |
| depression | mean efficacy at the spikes 0.50-0.81, full recovery within 500 ms; release fraction 0.3-0.6 per spike | utilisation 0.2-0.7 and recovery over hundreds of ms in cortical synapses | Tsodyks and Markram 1997; Abbott et al. 1997; Zucker and Regehr 2002 |
| firing rates | 1.9-3.4 Hz per unit recorded, 0.7-2.4 Hz exogenous | 0.1-10 Hz in cortical cultures | Wagenaar, Pine and Potter 2006 |
| network-state level | regimes of mean 0.45-1.1 s, or log-OU with correlation time 1.2-1.5 s; log-sd 0.55-0.7 | up / down and network states lasting 0.2-2 s | Sanchez-Vives and McCormick 2000 |
| within-block shape | quadratic, at most 1.40-fold per 10 s | slow drift within a 2-min recording sweep | |
| artifact gaps | 0.5-3 s, 5-10 % of the recording time, at least 1 s from block edges, independent of the spikes | blanking of stimulation and motion artifacts | |
| time stamps | multiples of 0.05 ms | 20-kHz multi-electrode-array sampling | |

Idealisations, all stated in the instruction: linear summation of evoked input; one transmission filter per
presynaptic unit for all its targets including itself (an autaptic or intrinsic burst spike lacks the axonal part
of the latency); presynaptic depression shared by all targets and also scaling the self term; a piecewise-linear
refractory recovery with no after-hyperpolarisation beyond 5 ms; independent levels per unit; a complete record
outside artifacts.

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
variant and the comparator, which approximate differently, agree within the tolerances. RUNTIME_TBD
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
Artifacts: 0.5-3 s, 5-10 % of the recording time, at least 1 s from block edges, independent of the spikes. Truth:
the generating `A`, its spectral radius, the realised evoked share of the recorded spikes. Times sampled at 20 kHz
(multiples of 0.05 ms). Ranges per dataset: `solution/evidence/facts.txt`.

