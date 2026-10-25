# How to make a TB-Science task hard enough to break frontier models

These are the author's (Abdullah's) research conclusions from studying approved TB-Science tasks
and our own pass5 failures. They are general rules. Apply them **whenever a task is designed, and
whenever a blind trial or `pass5RewardValidation` shows that an agent passes.**

## 1. A trap inside a fully stated model doesn't work

A strong agent does four things:

1. It writes a simulator from the instruction.
2. It runs its estimator on the simulated data.
3. It sees any bias.
4. It fixes the bias.

Our own tasks and the approved tasks agree on this. Among approved statistics tasks, the fully
specified ones are passed most often: `highdim-mediation` is passed about 35–40% of the time.

Seen in our tasks:

- **#381730.** Versions v1–v3 announced every confound, and all of them were solved. The careful
  Opus blind trial passed v4 and v5.
- **A second task (a fully stated selection and measurement-error likelihood problem).**
  - The careful trial passed the first build: a full likelihood with selection and errors in
    variables, validated on 9 of its own simulated scenarios. Its hidden-set errors were at
    reference precision.
  - Further features that a model simply assumes away biased it only slightly, well inside any
    fair tolerance, so they added no difficulty.

## 2. Difficulty survives only when the agent's own checks cannot see the error

This happens in three ways.

- **Hidden structure.** The agent's simulator encodes its own wrong guess, so its checks confirm
  that guess. Example: the approved *foraging* task, where GPT failed 17 of 17 runs.
- **Misleading self-check.** An adaptive search makes the agent's cross-validation look better
  than it really is. Example: the approved *symbolic-regression* task, with no passes in any
  trial.
- **Beyond simulation.** The answer needs exact precision or a proof, so simulation cannot check
  it.
  - Caveat from a concept we dropped (exact far-tail p-values): a precision wall fails when arbitrary
    precision is in the standard library (`decimal`, `fractions`) and the exact method is
    published.

## 3. The two model families fail differently

- **GPT stops early**, with a model that looks valid.
- **Claude follows plausible defaults.**

To break both, combine:

- a **long-diagnostic crux**: the right answer needs a long chain of checks that an early stopper
  never runs; and
- a **default-attractor crux**: the natural default choice is wrong, and nothing in a quick look
  says so.

## 4. Turing constraint

**State the metric and the threshold, and hide only the form of the structure.**

- The instruction must still resolve every verdict-changing convention (reviewer dimension A4).
  So say *that* a structure exists ("varies randomly within each session; its form is not
  given"), but never its form.
- Never add difficulty with formatting tricks, unstated conventions or oracle-only tolerances.

## Checklist when a blind agent passes

1. Did it pass because the model was fully stated? Then point 1 applies: hide the *form* of a
   structure, rather than adding another stated trap.
2. Read the passing agent's program. Its rigid assumptions are your candidate hidden
   structures. Prefer the ones its own simulator would reproduce wrongly (point 2).
3. Test cheaply first. Generate data with the candidate structure and run **the passing agent's
   own program** and the reference on it. Rebuild only if the agent's program misses by more than
   a fair tolerance while a flexible reference does not.
4. Check both failure styles (point 3): would an early-stopping agent and a default-following
   agent each be caught?
5. Re-run both blind trials (low effort and careful high effort) before any upload; see
   [`pass5` gate in CLAUDE.md](../CLAUDE.md).

## When both models solved a task (#393545 v3 -> v4, 2026-10-22)

v3 of #393545 (an HSMM with nonparametric bout laws, censored edges and a stated stationary start) was solved by both
roster models. Diagnosis and the rules that came out of it:

1. **Do not score parameters of the model the instruction describes.** If the target is a parameter of the standard
   model for the stated structure (here: one bout-length law per state), a careful agent fits that model and wins.
   Score a **functional the natural model gets systematically wrong even when fitted perfectly**: e.g. a unit-averaged
   quantity under hidden unit-level heterogeneity, where any pooled law is length-biased (fast units contribute more
   events). The previous winning solution then becomes a failing control; always run it as one.
2. **Add a target the natural model cannot produce at all** (between-unit SD of a unit-level mean): identified only
   through within-unit dependence, it needs a genuine deconvolution of the mixing law, and per-unit estimates are
   dominated by their own noise.
3. **Keep per-unit data thin and censored**, so "estimate each unit and average" is biased too.
4. **Compute the pooled (naive) bias of every candidate target before scoring it.** Under a pure scale factor the
   pooled time-weighted mean E[D^2]/E[D] equals the unit average exactly, so it added no difficulty and was dropped.
5. **Check every hidden set's identifiability early with two different correct estimators on the same file.** A
   large disagreement (hidden_6: +22 % vs +7 % on the SD) means a flat likelihood: change the data (lighter base
   tail, wider heterogeneity), not the tolerance.
6. **Make the independent comparator flexible enough for every generating form** (peaked laws need dense knots;
   a k-point mixing law needs at least k mixture components) or it fails calibration for its own reasons.

## Lessons from #393492 (both pass5 models solved v1; added by Claude Code on 2026-10-22, author to review)

v1 stated the whole model except one nuisance function (the routine-visit hazard shape `g`); both models wrote the
exact likelihood with a flexible `g` and passed. Version 2 was hardened as follows; the rules are general.

1. **A hidden nuisance FUNCTION inside a stated model is not a crux.** A flexible sieve (piecewise constant,
   spline) absorbs any shape. Hidden form only bites when the natural parametric choice is biased for the scored
   quantity; measure that, do not assume it (on #393492 a gamma frailty recovered the population mean of a
   two-point mixture to within 0.06: hidden distributional form adds little for a LINEAR functional such as a mean).
2. **Test redesigns with the previous winners' method.** The repository's own v1 reference is the closest proxy
   for what the models wrote. Generate candidate data, run that method, keep a structure only if it misses by
   more than twice the tolerance on most hidden sets. On #393492: patient heterogeneity −0.40 / −0.14 on q12,
   unlabelled event-triggered visits +0.37 on q12; both kept.
3. **Prefer structures that break the winning method BY CONSTRUCTION**, not by tuning:
   - unobserved heterogeneity with selection (relapse-prone units leave a state sooner, so pooled rates become
     exposure-weighted harmonic means: a Jensen gap no amount of data removes);
   - path-dependent (event-triggered) observation, which forces a state augmentation and a non-diagonal
     observation step; a current-state model cannot represent it.
4. **Stack independent cruxes that each need their own construction.** Every stated mechanism a model must
   implement correctly multiplies its per-rollout failure probability; pass5 needs one failure per model.
5. **Re-check the hidden-set design after every change:** a `fixed_answer` control must fail on most hidden sets
   (v1's first data let one constant answer fail only 1 of 33 checks: the parameter sets were too similar), and
   every hidden set must stay precise enough for the identifiability rule (spreading rates made two sets too
   imprecise; slow transitions and very short sojourns are the culprits).
6. **A richer exact model needs exact gradients to fit the time limit.** Numerical gradients over 40 parameters
   and a mixture over a grid were 10× too slow; a forward–backward adjoint through the matrix exponentials (checked
   against finite differences) plus warm-started stages brought a fit to ~250–315 s on 2 CPUs. Keep at least a 2×
   margin under the per-run limit, and remember memory: the 8 GB laptop runs at most 4 fits at once.
7. **Re-measure every "discoverable from the data" claim** before writing it; on #393492 two plausible claims were
   false as stated (a crude dispersion index was below 1).

## When both models solved a task (#393545 v3 -> v4, 2026-10-22)

v3 of #393545 (an HSMM with nonparametric bout laws, censored edges and a stated stationary start) was solved by both
roster models. Diagnosis and the rules that came out of it:

1. **Do not score parameters of the model the instruction describes.** If the target is a parameter of the standard
   model for the stated structure (here: one bout-length law per state), a careful agent fits that model and wins.
   Score a **functional the natural model gets systematically wrong even when fitted perfectly**: e.g. a unit-averaged
   quantity under hidden unit-level heterogeneity, where any pooled law is length-biased (fast units contribute more
   events). The previous winning solution then becomes a failing control; always run it as one.
2. **Add a target the natural model cannot produce at all** (between-unit SD of a unit-level mean): identified only
   through within-unit dependence, it needs a genuine deconvolution of the mixing law, and per-unit estimates are
   dominated by their own noise.
3. **Keep per-unit data thin and censored**, so "estimate each unit and average" is biased too.
4. **Compute the pooled (naive) bias of every candidate target before scoring it.** Under a pure scale factor the
   pooled time-weighted mean E[D^2]/E[D] equals the unit average exactly, so it added no difficulty and was dropped.
5. **Check every hidden set's identifiability early with two different correct estimators on the same file.** A
   large disagreement (hidden_6: +22 % vs +7 % on the SD) means a flat likelihood: change the data (lighter base
   tail, wider heterogeneity), not the tolerance.
6. **Make the independent comparator flexible enough for every generating form** (peaked laws need dense knots;
   a k-point mixing law needs at least k mixture components) or it fails calibration for its own reasons.

## When Opus [low] solved a fully stated inverse problem (#393490 v1 -> v2, 2026-10-25; added by Claude Code)

v1 of #393490 (force-clamp diffusion, exposure-averaged noisy frames, MFPT at unrecorded forces) was solved by
claude-opus-5-5 [low] at its first attempt. Its first plan, two steps into the trajectory, was the exact method
(Feynman-Kac exposure kernel inside an HMM); the rest was engineering. Rules drawn from it:

1. **A stated observation mechanism is a solved mechanism.** If the instruction describes how the data were produced
   (here: frame averaging, the noise level, the start), a strong agent writes the exact likelihood for it. "Exotic"
   (Feynman-Kac, Fourier inversion) is not "hard": the construction is in the literature and tractable.
2. **Hidden smooth functions are absorbed by sieves**, whatever their shape (second confirmation after #393492).
3. **Hairline passes are not difficulty.** Opus passed by 1e-5 on one check; a fair recalibration cannot turn that
   into a failure, and tightening tolerances only to catch it would be an oracle-only tolerance.
4. **Add latent structure that leaves the static data unchanged and whose effect on the scored quantity changes REGIME
   across the extrapolation range.** v2 adds diffusivity-only dynamic disorder (a hidden two-state switch of the
   diffusivity): the equilibrium histograms are identical, so no static check sees it, and the first-passage time
   crosses over from the quenched to the annealed regime as the query forces move away from the recorded ones. Any
   one-substate model, even calibrated exactly on the recorded times, misses both queries by construction; the
   previous winner's method becomes a failing control. Test such a candidate at population level first (exact
   functionals, no fitting: `dev/task-393490/v2/screen_v2.py`), then with the winner's own program on generated data.
5. **Prefer structures whose correct treatment needs state augmentation of the natural exact method** (here
   (substate, cell) instead of cell, plus the coupled first-passage system), not a new observation formula: the
   natural method cannot represent the data, while the augmented one stays tractable for the reference.
6. **Keep the run-time budget honest:** the augmented reference doubled the kernel cost; a coarse-to-fine schedule
   (24 then 48 cells) kept it near 600 s against an 1800 s limit.
