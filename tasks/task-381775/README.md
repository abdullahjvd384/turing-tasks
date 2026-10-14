# selective-publication-mean-effect

Write an estimator that recovers the mean true effect over all studies run in a literature from its published estimates and standard errors alone, when the distribution of true effects and the publication rule both have unstated forms, graded on hidden literatures.

## Difficulty

A meta-study of a research field has one row per published study: an estimate and its standard
error. Journals publish selectively, so the published estimates are not a fair sample. The
deliverable is an estimator of the mean true effect over **all studies run**, published or not,
graded on six unseen literatures of 10,000 to 12,000 published studies.

The instruction states the conditions under which this mean is identified (Andrews & Kasy 2019,
AER, Theorem 3): every study has its own true effect, drawn from a distribution $ G $
independently of the study's standard error; the estimate is normal around the true effect with
the reported standard error; publication depends only on $ t = $ estimate / standard error,
through one function $ p(t) $ per literature; standard errors spread continuously over a range
(0.1 to 0.5), with a law that is not given and differs between literatures. It adds a bound
($ p $ never below one tenth of its maximum) and says that **neither the form of $ G $ nor the
form of $ p $ is given**. The crux has four layers; each defeats a standard approach (numbers
are mean errors on fresh replicates of the hidden sets, tolerance 0.040; full tables in
Verification):

1. **No simple corrector works.** Random-effects pooling, PET-PEESE meta-regression and the mean
   of the most precise studies are off by 0.08 to 0.20 on every hidden literature. No precision
   band is clean: every $ G $ has mass on both sides of zero and publication depends on the sign
   of $ t $, so a precisely estimated wrong-sign effect is still suppressed.
2. **The expert default puts the misfit into the wrong function.** The selection model of the
   field (Hedges & Vevea; the applications of Andrews & Kasy) takes $ p $ as a step function at
   conventional critical values and $ G $ from a parametric family. With a skewed $ G $ it
   over-corrects by 0.15; with a smooth rise of $ p $ it under-corrects by 0.05 to 0.16. Its
   estimates are stable from sample to sample, so nothing looks wrong. Making $ G $ flexible, the
   natural first repair, fixes the first case and leaves the second (+0.04 to +0.14).
3. **A free $ p $ with a free $ G $ trades a tilt of $ p $ for a shift of $ G $.** For a normal
   $ G $ with standard deviation $ \tau $, multiplying $ p $ by $ e^{ct} $ moves the mean by
   $ c(\tau^2/s + s) $, nearly constant over standard errors of 0.1 to 0.5. A sieve for both
   functions (fixed or tuned by cross-validation) lands +0.03 to +0.14 off on average on the
   literatures with smooth selection, up to 0.15 on single fits; a step function with
   estimated cut points follows a smooth rise by a staircase and misses by +0.07 to +0.13.
4. **A parsimonious $ p $ with a free $ G $ loses moderate selection.** Where publication rises
   smoothly from a third or half of its maximum, a free $ G $ can absorb the rise almost
   completely; a structure search for $ p $ then finds no term worth adding and reports the
   uncorrected mean (0.07 to 0.13 too high). The answer needs a parsimonious model for **both**
   functions, with their structure diagnosed from the data: how many plateaus and transitions
   $ p $ has, and how many components $ G $ needs.

An agent's own checks cannot see the error in layers 2 to 4. Its simulator draws true effects and
publication rules from the families its estimator already assumes, so the estimator recovers the
truth on its own data. The structure is discoverable from the development literatures, which
contain step-shaped and smooth publication rules (one with a moderate floor) and skewed effect
distributions. The data are synthetic, so the truth is the mean of the planted $ G $, known
exactly. This is work for meta-analysts and meta-science researchers who correct a literature for
publication bias.

## Reference solution

`solution/estimate.py` maximises the likelihood of each published study given its standard
error:

- **Likelihood.** For a study with estimate $ y $, standard error $ s $ and $ t = y/s $ the
  contribution is $ p(t)\, m(y \mid s) / Z(s) $, where $ m(\cdot \mid s) $ is $ G $ convolved with
  $ N(0, s^2) $ and $ Z(s) = E[p(T) \mid s] $ is the probability that a study with that standard
  error is published. The number of unpublished studies and the law of the standard errors
  cancel.
- **True effects.** $ G $ is a mixture of $ C $ normal components ($ C $ = 1 to 4).
- **Publication probability.** $ p $ is a sequence of plateaus joined by $ R $ transitions
  ($ R $ = 0 to 3), each a normal CDF in $ t $ with free location and width; a width at its lower
  limit (0.05) is a step. With this form $ Z(s) $ is available in closed form. A penalty keeps
  $ p $ within the stated bound, which also keeps it positive between data points.
- **Structure selection.** Every structure $ (C, R) $ is fitted, started from its two simpler
  neighbours (one component split in two, or a transition inserted at ten locations, two widths
  and two directions, screened on a third of the studies), diagonal by diagonal of $ C + R $ until
  a whole diagonal brings no improvement. The structure with the smallest BIC is kept, so the
  forms of both functions are diagnosed from the data.
- **Numerics.** $ Z(s) $ is computed on 96 nodes in $ \log s $ and interpolated (cubic); analytic
  gradients and L-BFGS-B; the structures of one diagonal are fitted in two processes. The
  estimate is the mean of the fitted $ G $. A comparison of observed and fitted counts of $ t $
  within five strata of the standard error is written to the log as a diagnostic.

In the verifier image (2 CPUs) the six hidden literatures take 315 s in total; in calibration a
single literature took 10 to 90 s (limit 600 s). `solution/solve.sh` installs it as
`/root/estimator/estimate.py` and runs it on the development data.

## Verification

VERIFICATION_SECTION
