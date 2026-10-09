# Idea research brief — TB-Science slot #381775 (second idea)

## Goal

Find a task idea in **Statistics & Probability** (probability theory, mathematical statistics,
stochastic processes, statistical modelling) that:

- passes every platform gate (`CLAUDE.md`, `docs/REVIEW_CHECKS.md`);
- **reliably breaks BOTH frontier models**: `openai/gpt-6-sol` at max effort and
  `anthropic/claude-opus-5-5` at low effort. The lead says a single break in 5 trials "could be a
  fluke"; the task must be genuinely hard for both, at a high failure rate per attempt.

## Hard evidence from this project (what does NOT work)

| Task / version | Design | Outcome |
|---|---|---|
| #381730 v1–v3 | Hawkes process, fully stated; traps: seasonality, outages, heavy-tailed kernel, session levels | Every rollout passed. Strong models fit stated models with flexible, correct methods. |
| #381730 v4 | Same, plus a Neyman–Scott (incidental-parameter) trap: the natural MLE plugs in latent levels | Broke at least 1 rollout (old rule). Blind trials: the quick agent failed, the careful agent passed. |
| #381774 v1–v2 | Rough volatility, fully stated; traps: measurement error vs integration bias, noise, jumps | Every rollout passed. The blind expert simulated the stated model and fixed both biases. |
| #381775 v1 | Joint longitudinal–survival model with delayed entry; traps: plug-in vs integrate-out, entry selection on the random effects | **Both blind trials passed**, the quick one included. Both built the exact correct likelihood. |
| #381775 hardening | Random effects from an unspecified skewed mixture | Did not bite: the Gaussian joint MLE stays unbiased. |

**Core lesson.** If the instruction fully specifies a generative model, a strong agent:

1. writes its own simulator from the text;
2. validates its estimator on data where it knows the truth;
3. fixes every bias it finds.

Any trap that lives *inside the stated model* is defeated by this loop, at low effort too.
Strong models also know the specialist literature, e.g. delayed-entry joint models (Crowther et
al. 2016) and Fukasawa's Whittle estimator for rough volatility.

## Rubric for candidate ideas (score each 1–5 and justify)

1. **Self-simulation resistance.** Can the agent obtain or verify the answer by simulating what
   the instruction states? The best ideas make that loop impossible or misleading. For example:
   - the truth is beyond simulation precision;
   - the agent's simulator would encode its own misconception;
   - the decisive structure is real but its form is unknowable from the text and must be read off
     the data;
   - verification needs a proof or an exact computation, not an estimate.
2. **Breaks careful agents too.** Name the concrete step where a careful, validating GPT-6-max
   would still go wrong, and why.
3. **Fairness / no gimmick.** A methodical expert can succeed from the instruction. Every
   verdict-changing convention is stated. No riddle, formatting trick or oracle-only tolerance
   (REVIEW_CHECKS A4, B1.4, D1, D2).
4. **Real research workflow.** A named profession does this; not a textbook exercise.
5. **Programmatic, deterministic grading with an independent truth**: by construction, analytic,
   an independent solver, a proof checker, or published values.
6. **Buildable** by us: an oracle we can write and verify, an environment that fits 2 CPU / 4 GB
   and the platform's build limits, data under ~100 MB.
7. **Novelty.** No overlap with the approved TB-Science tasks
   (`harbor-framework/terminal-bench-science/tasks`) or public duplicates.

## Idea shapes to consider (not exhaustive)

- **Exact / high-precision probability computations** where Monte Carlo cannot reach the required
  accuracy and naive asymptotics are wrong: rare events, heavy tails, first passage, exact finite-n
  distributions.
- **Formal mathematics** (Lean 4 / Mathlib) in probability theory, graded by a proof checker. The
  approved list has 3 formal-mathematics tasks.
- **Identification problems** where the obvious estimand is not the target and only a specific
  design insight identifies it: causal inference with hidden structure, selection.
- **Real (non-synthetic) data** with real artefacts and a published or independently verifiable
  answer.
- **Long pipelines** where an early judgment cascades.
- **Inverse problems / deconvolution** with a nonparametric nuisance.

## Deliverable of the research

A ranked shortlist of 5–8 candidate ideas. Each comes with:

- a one-paragraph description;
- the crux and why it beats self-simulation;
- grading and truth source;
- risks;
- a rubric score.

Then a recommendation of the top 1–2 to prototype.
