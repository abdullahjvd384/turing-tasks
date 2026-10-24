# employment-state-dependence-misreported-panel

Estimate the true state dependence of monthly employment, and its average partial effect, from a labour-force
panel whose employment reports are misclassified, in which persons differ by a permanent propensity of
unspecified law and by a persistent, piecewise-constant latent component of unspecified form. The deliverable is
a program, graded on five hidden panels.

## Difficulty

Telling **true** state dependence (being employed last month raises this month's employment probability:
"scarring" in the unemployment literature, inertia in consumer choice) from **spurious** state dependence
(persistent unobserved differences that make outcomes autocorrelated) is the classic identification problem of
dynamic discrete-choice panels (Heckman 1981; Keane 1997; Wooldridge 2005; Stewart 2007; Dubé, Hitsch and Rossi
2010). Labour economists estimate it from monthly or quarterly labour-force surveys whose reported status is known
to be misclassified (Poterba and Summers 1986). Here the program sees 25 monthly reports per person (2,600-3,200
persons per panel) and a randomised outreach indicator, and must recover the coefficient $ \gamma $ of the true
previous state and the stationary average partial effect $ \Delta $. Several mechanisms each bias the natural
methods, by construction:

- **Permanent heterogeneity and initial conditions.** Persons differ by $ \alpha $ (law unspecified), and the panel
  starts in the middle of each person's history. Pooled logit reads the heterogeneity as state dependence. The
  textbook remedy, the dynamic random-effects logit with Wooldridge's (2005) initial-condition solution, is the
  default attractor of the task.
- **A persistent latent component $ W(t) $ of unspecified form.** It is serially correlated, piecewise constant
  and independent of $ \alpha $. Every estimator that allows only a time-constant person effect (Wooldridge's,
  dynamic fixed-effects logits) attributes the persistence of $ W $ to $ \gamma $. What identifies $ \gamma $ is
  the randomised outreach: last month's outreach moves this month's state only through last month's state. The
  agent must model $ W $ flexibly. A two-state regime chain, the natural "regime" guess, does not capture the
  birth-death, two-time-scale, skewed-trough, cyclic and semi-Markov forms of the hidden panels.
- **Misclassified reports, with the true previous state in the index.** Taking reports as states attenuates
  $ \gamma $, because every misreport creates two spurious transitions. The correct likelihood is a hidden chain on
  (true state) $ \times $ ($ W $ state), given $ \alpha $.
- **$ \Delta $ needs the whole latent law.** $ \Delta $ averages over the law of $ \alpha $ convolved with the
  stationary law of $ W $. Mistakes can cancel on $ \gamma $ (in the prototype, Wooldridge's estimator, which
  ignores both $ W $ and misclassification, got $ \gamma $ within 0.06 because the two biases have opposite signs)
  but not on $ \Delta $.

The data show the agent only reports. An agent's own simulator encodes its own guess about $ W $, so a
self-consistency check of a Wooldridge-type or two-regime model passes on simulated data and fails on the hidden
panels. A domain expert (an applied econometrician) would need two to four days to specify, implement and
validate the exact likelihood: forward-backward over (person-effect grid point, latent state, true state), the
stationary start, and EM with a flexible latent chain.

## Reference solution

`solution/estimate.py` maximises the exact likelihood of a flexible version of the stated class:
- $ \alpha $ nonparametric (free weights on the integer grid $ -7, \dots, 7 $);
- $ W $ a free 6-state Markov chain (free levels and a free, possibly non-reversible, transition matrix), which
  approximates any piecewise-constant stationary process;
- the month-0 state from the exact stationary law of $ (W, s) $ given $ \alpha $ (the outreach averaged with its
  observed frequency), as stated;
- the misclassification probabilities $ e_0, e_1 $ free.

The likelihood is a scaled forward-backward recursion for every person and $ \alpha $ point over the 12 states
($ W $ state $ \times $ true state), parallelised over persons with Numba. It is maximised by EM:
- closed-form updates of the $ \alpha $ weights, the $ W $ transition matrix and $ e_0, e_1 $;
- a weighted logistic regression for the $ W $ levels, $ \beta $ and $ \gamma $, including the stationary
  month-0 term;
- SQUAREM extrapolation, stopping when five iterations gain less than 0.5 log-likelihood units.

The program outputs $ \hat\gamma $ and $ \hat\Delta $ under the fitted $ \alpha $ weights and the stationary law of
the fitted chain.
