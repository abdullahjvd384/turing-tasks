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
- **#382828 (Tully–Fisher / Malmquist).**
  - The careful trial passed the v1 build: a full selection + errors-in-variables likelihood,
    validated on 9 of its own simulated scenarios. Its hidden-set errors were at reference
    precision.
  - Further features fully absorbed by a model that simply assumes them away (a uniform-density
    r² prior, Gaussian velocities) bias it by only ≈ 0.01 mag, inside any fair tolerance. The
    features tested were a non-uniform density along the line of sight and heavy-tailed peculiar
    velocities.

## 2. Difficulty survives only when the agent's own checks cannot see the error

This happens in three ways.

- **Hidden structure.** The agent's simulator encodes its own wrong guess, so its checks confirm
  that guess. Example: the approved *foraging* task, where GPT failed 17 of 17 runs.
- **Misleading self-check.** An adaptive search makes the agent's cross-validation look better
  than it really is. Example: the approved *symbolic-regression* task, with no passes in any
  trial.
- **Beyond simulation.** The answer needs exact precision or a proof, so simulation cannot check
  it.
  - Caveat from the dropped #382828 eigenvalue concept: a precision wall fails when arbitrary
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
