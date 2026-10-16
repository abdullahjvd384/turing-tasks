# hawkes-shared-activity-branching

Write an estimator that recovers the branching matrix and endogenous fractions of three-instrument order-flow Hawkes processes with heavy-tailed reaction delays, a randomly varying market-wide activity level shared by the instruments and recording outages, graded on hidden datasets.

## Difficulty

How much order flow is *endogenous*, meaning triggered by earlier trading rather than by outside
information, is a central question in market microstructure. It is estimated by fitting a
multivariate Hawkes process and reading off the branching matrix and its spectral radius. The
data are 20 trading sessions of event times for three related instruments. The deliverable is
an estimator, graded on six unseen datasets from the same family.

The excitation model is stated exactly (the truncated power-law kernel family), and so are the
metrics and the tolerances. The background is stated as a time-of-day shape per instrument times
a random **activity level that is shared by the three instruments**, varies within every session
and does not depend on the events. The **form of that level process is not given**. In the data
it is a market-wide regime process: the level holds for minutes (on average 7–20 minutes, by
dataset) and then jumps, at unobserved times, for all three instruments at once. This is how
activity behaves in real order flow (news and liquidity regimes hit related instruments
together), and it creates two cruxes:

1. **The level process has to be found, not assumed.** A background whose levels are independent
   from one time block to the next (random effects on 15- or 5-minute blocks, the textbook doubly
   stochastic model) misses that a regime persists across block boundaries and switches inside
   blocks. The excess clustering is read as self-excitation and the spectral radius comes out far
   too high. Free levels per block are biased the other way on some sets (Neyman–Scott) and too
   high on others; one level per session is far too high.
2. **The sharing has to be used.** Each instrument alone sees only a handful of events per
   regime, so a level modelled per instrument, even a correctly persistent one, cannot track the
   common swings, and their co-movement across instruments is read as **cross-excitation**. The
   reference solution of the closely related task `hawkes-branching-inference` (a hidden Markov
   level per instrument) and a log-Gaussian AR(1) level per instrument both fail here.
3. **An agent's own checks cannot see the error.** No ground truth is shipped. An agent that
   assumes a block model, or a level per instrument, and validates it on simulations of that same
   assumption gets a clean bill of health. The structure is discoverable from the data: the kernel
   is zero beyond 600 s, so any correlation of event counts at lags longer than 10 minutes, within
   or across instruments, can only come from the background, and it shows both the persistence
   and the common level. The verdict does not depend on guessing the exact form: a shared
   log-Gaussian AR(1) level, which is not how the data were generated, passes as well as the
   reference.
4. **Heavy-tailed reaction times and recording outages.** The kernel tail reaches 10 minutes,
   and events keep happening and triggering while nothing is recorded.

Every flawed fit runs without complaint and gives a plausible answer. The data are synthetic, so
the truth is known. This is work for market-microstructure researchers and statisticians who fit
doubly stochastic point processes.

## Reference solution

`solution/estimate.py` runs an EM algorithm for the model:

- **Latent variables.** Each event's parent (background or an earlier event) and, for every
  session, the whole path of the **shared activity level**.
- **Level path integrated out.** The level is modelled as a hidden Markov jump process: it is
  drawn at the open and redrawn at Poisson times, each time from a lognormal distribution. Its
  posterior is computed by a **forward–backward recursion over one chain per session** whose
  emission contains the events of all three instruments, on a 30-s time grid and a 61-point
  log-level grid. The switching rate and the level log-sd are re-estimated in every M-step, so the
  levels are never point-estimated.
- **Kernel.** The exact truncated power law per triggering instrument. `(c_j, γ_j)` are maximised
  from a weighted lag histogram, the sufficient statistic of the E-step.
- **Background shape.** A 26-bin (15-minute) time-of-day profile per instrument, shared by all
  sessions. The branching matrix and the profiles have closed-form M-steps.
- **Recorded time only.** Compensators are integrated only over recorded time (sessions minus
  outages), and excitation is reset at each close.
- **Endogenous fraction.** One minus the expected number of background events divided by the
  recorded count.

The pair loops and the forward–backward recursion run on two threads. `solution/solve.sh` installs
it as `/root/estimator/estimate.py` and runs it on the development data.

## Verification

VERIFICATION_PLACEHOLDER
