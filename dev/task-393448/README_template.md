# hawk-alarm-silence

Write an estimator that recovers the contagious-calling matrix, its spectral radius, the response shares and the
share of hawk alarm calls from 24-day passive-acoustic records of a mixed winter flock of three tit species, in which
unlabelled high-pitched seet alarm calls, relayed in short bursts and overlapping in peak frequency with the species'
own high contact calls, freeze all other calling for up to 15 minutes under a hidden flock level, graded on hidden
datasets.

## Difficulty

How much of a flock's calling is a response to other calls is read off a mutually exciting (Hawkes) model of call
times (Hawkes 1971): the response matrix and its spectral radius measure how strongly calling spreads. Raptors shape
the record twice. A hawk sighting draws high, thin seet alarm calls that other birds relay within seconds (Marler
1955; Magrath et al. 2015), and then the flock freezes and falls silent for minutes (mean freeze 4.8 min, up to
15 min: Gaddis 1980). Seet calls are pure tones near 8 kHz, a band the tits' own thin contact calls share, and the
classifier's species label of a seet call says nothing about its caller.

1. **Which calls are seet calls is identified only by the freeze that follows them (the crux).** The seet calls'
   peak-frequency law has the same flat-topped form as the high contact calls (seet calls are SEET_IN_BAND of the
   calls in 6.8-9.0 kHz), so no frequency threshold or frequency mixture separates them. A seet call starts (and every
   later one restarts) a freeze that multiplies all spontaneous calling and all responses; a contact call does not.
   Making one call a seet call therefore changes the likelihood of every call up to the next seet call, a non-local
   latent move. Fits that classify by frequency miss the alarm share by large factors (`thr74`, `thr80`); a fit that
   uses the frequencies, the relay bursts and the encounter rate but no silence (`marks`) has no handle on the
   in-band calls; a generic Hawkes fit with a smoothed level (`smoother_w2`, `smoother_w10`) and #392739's reference
   (`v392739`, built for co-evoked alarm clusters) fail on every scored quantity (Controls).
2. **The freeze also multiplies the responses.** The response exposure of a call is
   `integral Phi(t_l + s) g(s) ds` over a delay law with a minutes-long tail (median 16-29 s, 90 % of the response
   mass within 145-213 s, 99 % within 408-436 s), not the kernel mass: a fit without the silence reads the freeze as
   weak contagion, and a delay law fitted to the observed delays alone is too light, because the freezes (Phi < 0.5
   on 12-27 % of daylight) cut off the late responses.
3. **A hidden flock level** (presence near the recorder) of unstated form multiplies the spontaneous calls of all
   three species and the hawk-alarm rate. It is strong (SD 0.92-0.95 of its mean) and in these data changes over
   hours, while the stated bound guarantees persistence only over 10 min: its persistence has to be learned from the
   data. A level estimated freely per window of the stated persistence (10 min; a window with calls holds 18-23 on
   average) absorbs the bursts of contagious calling and biases the matrix and the response shares down. The full
   stated model with such a level misses on every hidden file, with 10-min windows (`window600`), with the
   censoring-corrected delay fit (`window600x`) and with 20-min windows (`window1200`) (Controls). At a time resolution
   that could follow a 4-5-min freeze the level absorbs the freeze and the seet labels stall (PROJECT_LOG section 9).
   The level has to be a persistent latent process whose persistence is estimated, with its uncertainty integrated
   out.

**An agent's own checks cannot see the errors.** No ground truth is shipped; an excitatory fit simulated by the agent
reproduces call counts and bursts, and the aggregate dip after high calls is mild (plot 3 below). The data are
synthetic, so the truth is known by construction. This is work for behavioural ecologists and statisticians who fit
self-exciting point processes to acoustic records.

**Physical premise** (`solution/evidence/premise_table.txt`, revision 3, strict check-10 review passed; figures over 18
validation realisations of the 9 specifications). One recorder in a mixed wood at 51 N, 10 December - 2 January,
local mean solar time.

PREMISE_ROWS

Idealisations, all stated in the instruction: detection complete; seet labels uninformative; one freeze curve per
dataset after every seet call (real freezes vary, SD 3.2 min); activity steps on at civil dawn and off at civil dusk;
responses not scaled by the flock level (3.1-5.3 % of the response mass lies beyond 300 s; the level's correlation over the 8-min response window is at least 0.92); peak frequency
independent of time and cause; daily shape and rates constant apart from the dates' sun times.

**Expert time: about 20 hours** for a statistician who fits Hawkes processes by EM: diagnostics and the choice of the
latent structure (2 h), the seet class with relays and an uninformative label (3 h), the freeze as a label-dependent
factor with its exposure on the responses (6 h), the stochastic EM with the shared level and its persistence bound
(5 h), validation on simulations of the stated class, including finding the stalled-label failure (3 h), speed-up to
the 600-s limit (1 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985) over the latent role of every call: a seet call
opening a hawk-alarm event, a seet call relaying an earlier one (0.2-3 s), a spontaneous contact call, or a response
to any earlier call within 480.3 s. Each sweep visits the calls in time order and draws each role from its full
conditional. The seet option carries the free seet frequency histogram, the label probabilities, the event or relay
intensity, `exp(-mu)` for the relays it may evoke, and the change of the likelihood of every contact call and
response up to the next seet call when the freeze is restarted at that call (the sum of log Phi changes minus the
change of the integrated intensity of all calls, on a 2-s grid). The flock level is a Markov jump process on a
31-point log grid with 300-s steps, drawn by forward filtering / backward sampling (Carter and Kohn 1994), its jump
probability capped by the stated correlation bound. M-step every sweep: profiles, event rate, relay law, the two
frequency histograms, `psi` (rate ratio per bin, then a weighted isotonic projection), the delay parameters and `A`
(exact likelihood given the roles, exposure `sum_l integral Phi(t_l + s) g_j(s) ds` at 25 lag-bin midpoints).
Start: calls at or above 8.45 kHz are seet calls; 300 sweeps, fixed seed, second half averaged; shares
Rao-Blackwellised. Approximations and their measured size: the responses of a seet call are modelled through its
label column instead of its latent caller (they are 0.5-0.7 % of the calls of the hidden files, `premise_extra.txt`); 15-min profiles while sunrise and
sunset drift by 10-11 min; 300-s level steps; the chain's remaining dependence on its start (PROJECT_LOG section 9);
the approximation-free variant (below) lands within the tolerances. REF_TIMING `solution/solve.sh` installs it and
runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 711-713 development, 7101-7106 hidden): sun times per date at 51 N
(NOAA approximation), nothing outside civil twilight. Flock level `M(t)`: mean 1, log-sd 0.78-0.80, time scale
6000-9000 s (jump, log-OU on a 10-s grid, gamma(3) semi-Markov). Hawk-alarm events: Poisson, `r M(t) day(t)` with
`r` 2.5-3.5 per daylight hour; each opens with a seet call, every seet call relayed by Poisson(`mu`) seet calls
(`mu` 0.60-0.75) at scaled-beta delays on [0.2, 3] s; seet label and latent caller drawn independently from the same
probabilities; seet peak frequency uniform over 1.8 kHz centred at 7.7-8.1 kHz, blurred by 0.15 kHz. Freeze:
`psi(u) = 1 - (1 - psi0) r(u)`, truncated exponential (scale 400-450 s), ramp (flat to 150-180 s, linear to
430-470 s) or logistic (midpoint 270-320 s), `psi0` 0.05-0.18, deficit 253-291 s, span 900 s. Spontaneous calls:
`m_i M(t) shape_i(t) Phi(t)`, shape = daylight window (logistic edges 0.35 h) times a morning and a smaller afternoon
peak. Responses: Poisson(`A[i][j]`) candidates per call (seet calls through their caller) at 0.3 s + truncated-Lomax
delays on [0, 480] s (`c` 9.6-15 s, `gamma` 0.50-0.62), each kept with probability `Phi` (and only inside civil
twilight); `A[j][j]` 0.40-0.50, at least 2.67 times every other entry of its column, spectral radius 0.50-0.61. Contact-call peak
frequency: per species a truncated normal (modes 3.0-6.0 kHz) plus a flat high component (12-34 % of calls, 6.9-8.9
kHz). Times to the millisecond, frequencies to 0.01 kHz.

**Synthetic-data plot and comparison with the reference** (`solution/evidence/synthetic_plots.txt`, development
dataset 1; text plots, the upload holds no images):

SYNTH_PLOTS

REF_VS_TRUTH

## Verification

VERIFICATION_TEXT

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Marler, P. (1955). Characteristics of some animal calls. Nature 176, 6-8. Gaddis, P. (1980). Mixed
flocks, accipiters, and antipredator behavior. Condor 82(3), 348-349. Celeux, G. and Diebolt, J. (1985). The SEM
algorithm: a probabilistic teacher algorithm derived from the EM algorithm for the mixture problem. Computational
Statistics Quarterly 2, 73-82. Klump, G. M., Kretzschmar, E. and Curio, E. (1986). The hearing of an avian predator
and its avian prey. Behavioral Ecology and Sociobiology 18(5), 317-323. Ekman, J. (1989). Ecology of non-breeding
social systems of Parus. Wilson Bulletin 101(2), 263-288. Carter, C. K. and Kohn, R. (1994). On Gibbs sampling for
state space models. Biometrika 81(3), 541-553. Kondo, N. and Watanabe, S. (2009). Contact calls: information and
social function. Japanese Psychological Research 51(3), 197-208. Magrath, R. D., Haff, T. M., Fallow, P. M. and
Radford, A. N. (2015). Eavesdropping on heterospecific alarm calls: from mechanisms to consequences. Biological
Reviews 90(2), 560-586. Smith, S. M. (1991). The Black-capped Chickadee: Behavioral Ecology and Natural History.
Cornell University Press.

Not run (author's decision): blind / model trials. Difficulty is shown by deterministic controls run by the real
verifier, among them full implementations of the stated model with a window-wise free level (`window600`,
`window600x`, `window1200`).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
