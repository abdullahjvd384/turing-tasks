# employment-state-dependence-misreported-panel

Estimate the true state dependence of monthly employment, and its stationary average partial effect, from a
labour-force panel whose reported statuses are misclassified at unknown rates (the true status is verified in a random
tenth of person-months), in which persons differ by a permanent propensity of unspecified law and by a persistent,
piecewise-constant latent component of unspecified form. The deliverable is a program, graded on five hidden
panels.

## Difficulty

Telling **true** state dependence (being employed last month raises this month's employment probability: the
"scarring" of unemployment, inertia in consumer choice) from **spurious** state dependence (persistent unobserved
differences that make outcomes autocorrelated) is the classic identification problem of dynamic discrete-choice
panels (Heckman 1981; Keane 1997; Wooldridge 2005; Stewart 2007; Dubé, Hitsch and Rossi 2010). Labour economists
estimate it from monthly labour-force panels whose reported status is known to be misclassified (Poterba and Summers
1986). Here the program sees 37 monthly reported statuses per person (3,800-4,200 persons per panel), the true
status from administrative records in a random tenth of person-months, and a randomised monthly outreach
indicator. It must recover the coefficient
$ \gamma $ of the previous state and the stationary average partial effect $ \Delta $. Several mechanisms each bias
the natural methods, by construction:

- **Permanent heterogeneity and initial conditions.** Persons differ by $ \alpha $ (law unspecified), and the
  panel starts in the middle of each person's history. Pooled logit reads the heterogeneity as state dependence.
  The textbook remedy, the dynamic random-effects logit with Wooldridge's (2005) initial-condition solution, is the
  default attractor of the task.
- **A persistent latent component $ W(t) $ of unspecified form.** It is serially correlated, piecewise constant
  and independent of $ \alpha $. Every estimator that allows only a time-constant person effect (Wooldridge's,
  dynamic fixed-effects logits) attributes the persistence of $ W $ to $ \gamma $. A local smoother of each
  person's level absorbs part of the true state dependence instead. What identifies $ \gamma $ is the randomised
  outreach: last month's outreach moves this month's state only through last month's state. The likelihood is flat
  along the direction in which the persistence of $ W $ and $ \gamma $ trade off ({FLAT}), so a fit that stops
  when EM slows down is biased. The forms in the hidden panels are a birth-death walk, a slow regime plus a fast
  redraw component, rare deep troughs, a non-reversible three-level cycle and a semi-Markov regime process with a
  duration-dependent switching hazard.
- **Misreported statuses, with the TRUE previous status in the index.** Taking reports as statuses attenuates
  $ \gamma $, because every misreport creates two spurious transitions. The obvious correction, replacing reports by
  the verified value where one exists, leaves 90 % of the months uncorrected and is just as biased. The correct
  likelihood is a hidden chain on (latent component) $ \times $ (true status) for every person, with the verified
  months as exact observations; this also identifies $ e_0, e_1 $.
- **$ \Delta $ needs the whole latent law.** $ \Delta $ averages $ F(\alpha + W + \gamma) - F(\alpha + W) $ over the
  law of $ \alpha $ convolved with the stationary law of $ W $, which no reduced-form statistic of the data gives.

The data show the agent only reports, a sparse verified sub-sample and the outreach. An agent's own simulator encodes its own guess about
$ W $, so a self-check of a Wooldridge-type model on its own simulated data passes, and the same model fails on the
hidden panels. A domain expert (an applied econometrician) would need two to four days to specify, implement and
validate the exact likelihood (forward-backward over the latent component and the true status for every point of
the person-effect distribution, with the verified months and the stationary start), to fit it reliably along the flat ridge, and to compute $ \Delta $ from
the fitted latent law.

## Reference solution

`solution/estimate.py` maximises the exact likelihood of a flexible version of the stated class:
- $ \alpha $ nonparametric: a discrete law with free weights and free support points (started on the integer grid
  $ -7, \dots, 7 $);
- $ W $ a 6-state Markov chain with free levels and a free, possibly non-reversible, transition matrix, restricted
  to the stated class: every state keeps its level with probability at least 0.92. EM uses the exact constrained
  M-step (a row's diagonal raised to 0.92, the rest rescaled), and the polish works on a parametrisation that
  cannot leave the class. Without the restriction the chain uses fast-switching states, which the stated model
  excludes, to trade off against $ \gamma $ and the misreporting: on one hidden file that moved $ \gamma $ by
  -0.17 at a log-likelihood about 15 units higher;
- the true status latent, with free misreporting probabilities $ e_0, e_1 $; a verified month is an exact
  observation of it;
- the month-0 state from the exact stationary law of $ (s, W) $ given $ \alpha $ (the outreach averaged with its
  observed frequency), as stated.

The likelihood is a scaled forward-backward recursion over (W state, true status) for every person and $ \alpha $
point. The transition factorises ($ W $ moves first, then the status given the new $ W $), so a month costs
$ O(J^2) $; the recursion is parallelised over persons with Numba. It is maximised by EM:
- closed-form updates of the $ \alpha $ weights, the $ W $ transition matrix and $ e_0, e_1 $;
- a weighted logistic regression for the $ \alpha $ points, the $ W $ levels, $ \beta $ and $ \gamma $, including
  the stationary month-0 term;
- SQUAREM extrapolation, from two starts (spread levels; two groups of Erlang-like phases, which reaches the
  configurations that represent regimes with regular durations; without it the semi-Markov file was biased by
  -0.08 to -0.13).

Because the likelihood is flat along the direction in which the persistence of $ W $ and $ \gamma $ trade off, every
EM fit is then polished by L-BFGS on the exact log-likelihood. Its gradient comes from one E-step by Fisher's
identity, checked against finite differences. The better of the two starts gets a final polish. It outputs $ \hat\gamma $
and $ \hat\Delta $ under the fitted $ \alpha $ law and the stationary law of the fitted chain. Run time:
{ORACLE_TIME}.

## Verification

{VERIFICATION}
