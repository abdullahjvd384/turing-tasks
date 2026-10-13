# How to generate a TB-Science task idea

Claiming a task on eval.turing.com gives you an **empty slot** in a domain batch (for example
`mathematical-sciences-2`). The idea comes from **you**, the domain expert.

## 1. The pattern that works

> A real analysis from your field where the **standard / textbook method quietly gives a wrong
> answer**, an expert knows why, and the correct answer can be **checked by a program** against
> a truth that does not come from your own solution.

Frontier models are good at "fit the stated model". They fail when the hard part is a
**judgement an expert makes**: which estimator, which correction, which confound, which model
family. Coding is rarely the bottleneck.

## 2. The seven gates (guidelines v2): answer yes to all

1. A program can grade it, deterministically and fast.
2. It is specific enough that two experts would write nearly the same grader.
3. It is solvable, because you deliver a working solution.
4. It is hard: PhD-level or several years of experience.
5. It is real research, not a textbook exercise.
6. It is in scope: life, physical, earth, mathematical or engineering sciences.
7. It grades the result, not the route.

## 3. Where ground truth comes from (pick one)

- **Synthetic data with a planted truth.** Easiest, and used here: simulate from known
  parameters and record the latent labels too.
- Analytic or closed-form results.
- An independent solver or library the oracle does not use.
- Published values with a citation.
- A proof checker (Lean 4 / Mathlib) for formal mathematics.

Never use values produced by your own oracle.

## 4. Brainstorm checklist (mathematical sciences)

| Field | Idea shapes |
|---|---|
| statistics | hidden confounding; informative missingness/censoring; heavy tails; dependence; mis-specified model families; selection effects; multiple testing |
| stochastic processes | self-exciting/point processes (Hawkes); branching processes with under-ascertainment; semi-Markov durations; rough/fractional processes with noise |
| extreme values | declustering and the extremal index; nonstationary thresholds; return levels |
| operations research | interacting constraints; optimality certificates; robust/stochastic programs |
| applied mathematics | ill-conditioned inverse problems; stiffness; manufactured solutions |
| formal mathematics | Lean 4 proofs against a frozen statement |

Check overlap against the approved list:
https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks

## 5. Make it hard *scientifically* (lessons from #381730)

1. **Prototype before building.** Simulate, fit the naive method and the expert method over
   20–40 replicates, and confirm that `naive bias ≫ expert noise`.
2. **Layer realistic confounds**, each of which biases the textbook fit:
   - seasonality (intraday U-shape);
   - missing data (outages);
   - **model-family mismatch** (a heavy-tailed kernel where the textbook assumes exponential).
3. **State what's needed for identifiability, withhold the crux.** The instruction must make
   the answer unique (conventions, supports, definitions), but must not prescribe the method or
   reveal the shape of the confound. In v1 the exponential kernel form was stated, and both
   frontier models passed. In v2 only the kernel's support is stated, and the exponential fit is
   biased low by 0.06–0.14 in ρ.
4. **Make the deliverable a program graded on hidden data.** This stops hand-tuning and
   satisfies the Data Quality held-out rule.
5. **Never make it hard by formatting, decimals or oracle-only tolerances.** Reviewers reject
   those.

**Update (author's research):** layering stated confounds is not enough. A strong agent simulates
the stated model and fixes the bias it sees. The rules that do work (hidden structure, a
misleading self-check, beyond simulation, and combining a long-diagnostic crux with a
default-attractor crux) are in [HARDENING_PRINCIPLES.md](HARDENING_PRINCIPLES.md).

## 6. Then

Write a one-page design brief (see `docs/task-381730/design-brief.md`): the model, the traps, the data,
the output contract, the grading, the tolerance calibration, the folder layout and the open
decisions. Get the author's choice of framing, then build.
