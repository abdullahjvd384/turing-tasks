# deferred-charting-cascades

Write an estimator that recovers the cascade matrix and the caused fractions of an intensive-care bed's monitor
alarms, pump alarms and nursing interventions, modelled as a Hawkes process with a heavy-tailed delay and a randomly
varying activity level per type, where interventions are recorded only when their chart entry is saved, after a delay
of unstated law and, while alarms keep the bedside terminal busy, only after the alarms stop, graded on hidden datasets.

## Difficulty

Alarm fatigue is a patient-safety problem: most bedside alarms are false or non-actionable, and many are set off by
the care itself (suctioning, repositioning, line handling; Drew et al. 2014). Which share of the alarm load is caused
by interventions, and which interventions answer alarms, is read off a mutually exciting (Hawkes) model of the event
stream (#381730's model, adapted from order flow to the bedside): its cascade matrix and spectral radius say how
strongly events propagate. Interventions, however, enter the record when the nurse saves the chart entry, not when
they happen, and the terminal cannot save while an alarm is sounding (busy for 60 s after every alarm), so a save
attempted during an alarm burst waits until the burst is over.

1. **The recording time depends on the cascade (new crux, default attractor).** An intervention that set off alarms
   is recorded after the alarms it caused: recorded order is not causal order. A Hawkes fit on the recorded times
   (`naive`, exact level model) reads intervention -> alarm as alarm -> intervention: worst matrix entry off by 0.27 to
   0.51 on the six hidden files (spectral radius -0.12 to -0.22, fractions off by up to 0.63). The careful repair, latent true
   times with a free delay law estimated jointly (`iid_delay`), still fails every file (worst check 1.96 to 3.71 times its tolerance; matrix entry off by 0.11 to 0.20): the delay is not
   independent of the cascade, it is long exactly for the interventions that caused alarms, and an intervention that
   answers an alarm is charted after the alarms that keep the terminal busy. Placing each deferred entry at the
   start of its busy period (`busy_start`) fails by 7 to 12 times the tolerance. The correct treatment models the charting rule itself:
   each save is either a free save at `tau + D` or the end of a busy period in which the attempt `tau + D` fell,
   which the alarm record identifies, and the latent intervention times must be integrated out inside the cascade
   likelihood.
2. **Hidden persistent activity level (from #381730).** The exogenous rate of each type varies randomly with a form
   that is not given and differs between datasets (Markov jumps, a log-Ornstein-Uhlenbeck process, semi-Markov
   regimes); only a correlation and a spread bound are stated. Leaving it out (`nolevel`, charting exact) fails every file by
   1.36 to 2.72 times the tolerance (spectral radius +0.04 to +0.08); GPT-6's pooled smoother of the level (from #392739), plugged into the exact charting model at widths 5,
   15 and 45 minutes, fails every file by 1.20 to 2.72 times. This crux is the weaker one.

Every flawed fit converges to a plausible answer without a warning sign. The data are synthetic, so the truth is
known by construction. This is work for statisticians and clinical informaticians who fit self-exciting point
processes to monitoring data.

**Physical premise.** One bed, ten stays of 72 h, 17,400 to 23,500 events per dataset: about 330 to 530 alarms and
170 to 260 charted interventions per day, the order of magnitude of alarm loads reported for monitored ICU beds
(Drew et al. 2014; Cvach 2012). Artefact alarms within seconds of handling (`c` 1 to 4 s for the
intervention kernel), responses to alarms within seconds to minutes (`c` 2 to 9 s, power-law tail to 600 s), a
charting delay that mixes bedside real-time entries with entries made tens of seconds to five minutes later, and a 60-s busy
period after each alarm. Idealisations, all stated in the instruction: linear cascades with one delay law per causing
type, independent activity levels, complete device records, one fixed terminal rule.

**Expert time: about 20 hours** for a statistician who fits Hawkes processes by EM: diagnostics (why the recorded
intervention-alarm lags are asymmetric and bunched at busy-period ends) and the choice of the latent structure
(3 h), the charting likelihood with free and deferred saves and a free delay law (4 h), the latent-time sampler
inside the cascade likelihood, including the bookkeeping of every event between the old and new position (5 h), the
level by forward filtering and backward sampling (3 h), validation on simulations of the stated class and its edges
(3 h), speed-up to the 1200-s limit (2 h).

## Reference solution

`solution/estimate.py`, a stochastic EM (Celeux and Diebolt 1985). Latent: every intervention's true time `tau`,
every event's cause (background or an earlier event, Gibbs), the level path. `tau` is moved by Metropolis-Hastings
given all other times with the causes integrated out: independence proposals drawn from the charting rule with the
current delay law (free save: `tau = r - D`; deferred: an attempt uniform on the busy period minus `D`), under which
the observation term cancels, and Gaussian random walks of 0.5 and 5 s; every event whose intensity the move changes
(between the old and the new position plus 600 s) enters the acceptance ratio. The charting term is the delay
density at `r - tau` for a free save and `P(attempt in the busy period)` for a deferred one. The delay law is a
29-bin histogram on [0, 300] s; the level a Markov jump process on a 41-point log grid with a free jump law, sampled
by forward filtering and backward sampling (Carter and Kohn 1994); a 24-bin daily profile per type; stays are
independent and run in parallel on two threads. M-step each sweep: `A` and `(c_j, gamma_j)` by the truncated
likelihood within the stated ranges with discharge censoring, the delay histogram, the profile, the level
parameters. 1000 sweeps (fixed seed, deterministic), the second half averaged; the caused fraction is the average
label probability. Approximations: the level on a 60-s, 41-point grid, a 29-bin delay histogram; `fine_variant`
(30-s, 61-point level, 1500 sweeps, 15 proposals) agrees within the tolerance. TIMING. `solution/solve.sh` installs
it and runs it on the development data.

**Generation.** `tests/generate_data.py` (seeds 41-43 development, 4101-4106 hidden): ten stays of 72 h (07:00 on day
1, 6 h apart). Exogenous events are a Cox process `L_i(t) m_i s_i(hour)` with `s_i(h) = 1 + amp_i cos(2 pi (h -
peak_i) / 24)` (`amp` 0.3 to 0.6) and a mean-1 level per type and stay of log-sd 0.55 to 0.7 and correlation time
1500 to 3600 s (Markov jump, log-OU, semi-Markov with gamma(3) regimes), started stationary in every stay. Every
event causes Poisson(`A[i][j]`) events at truncated-Lomax delays (hidden: `c` 1.0 to 9 s, `gamma` 0.45 to 0.85,
spectral radius 0.43 to 0.56; the dominant direction varies: `A[0][2]` 0.10 to 0.60, `A[2][0]` 0.10 to 0.40). The save
delay `D` is a real-time component (uniform on [0, 0.8..2] s, weight 0.35 to 0.60) plus a delayed component
(uniform, shifted gamma or shifted log-normal, capped at 300 s); busy 60 s after every alarm; saves after discharge
lost. Times are rounded to the millisecond. Truth: `A`, its spectral radius, the realised caused share of the recorded
events. Ranges per dataset: `solution/evidence/facts.txt`.

## Verification

VERIFICATION_TEXT

References: Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. Biometrika
58(1), 83-90. Celeux, G. and Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the
EM algorithm for the mixture problem. Computational Statistics Quarterly 2, 73-82. Carter, C. K. and Kohn, R. (1994).
On Gibbs sampling for state space models. Biometrika 81(3), 541-553. Cvach, M. (2012). Monitor alarm fatigue: an integrative review. Biomedical Instrumentation and
Technology 46(4), 268-277. Drew, B. J. et al. (2014). Insights into the problem of alarm fatigue with physiologic
monitor devices: a comprehensive observational study of consecutive intensive care unit patients. PLoS ONE 9(10),
e110274.

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile-likelihood scans.
