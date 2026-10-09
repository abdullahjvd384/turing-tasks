# Synthesis of the idea research for #381775 (2026-10-09)

Inputs:

- `RESEARCH_BRIEF.md`: goal, rubric, and our own failed designs;
- `approved_tasks_survey.md`: all 70 approved TB-Science tasks, with frontier pass/fail counts from
  the CI tables;
- `failure_modes_research.md`: web literature on where frontier agents fail. Claims are marked
  verified / abstract / summary-only; one fetched summary was hallucinated and is flagged;
- `candidates_v1.md`: 19 vetted candidate ideas.

## 1. What the three independent lines of evidence agree on

1. **A trap inside a fully stated model does not survive a careful agent.** Our own blind trials
   show it, and so do the approved tasks: the stated-model statistics tasks have the *highest* pass
   rates, highdim-mediation about 35–40%. The literature says the same: implementing a stated
   method is now 92–98% solved.
2. **Difficulty survives only when the agent's self-check cannot see the error.** There are three
   ways that happens:
   - **Hidden structure with a healthy-looking default.** The agent's simulator encodes its own
     model choice, so validation confirms the misconception. Evidence: foraging, GPT-5.6-sol 0/17
     and Opus 5 7/17.
   - **The self-check misleads.** Adaptive search inflates the agent's own CV. Evidence:
     symbolic-regression, 0 passes over 20 trials and 4 model families.
   - **Correctness needs what simulation cannot give.** This covers a precision wall, a derivation
     wall and a proof. In TB-Science it is unexplored for exact probability, and formal proofs
     exist only in other fields.
3. **The two families fail differently:**
   - GPT stops early with a valid-looking model;
   - Claude follows plausible defaults.

   To break **both**, combine a crux that needs a long diagnostic with a default-attractor or
   weak-signal crux, and grade on sealed data.
4. **Turing-specific constraint.** Our reviewers require stated metrics and thresholds (A2, A4).
   Hide the *form* of the structure, never the grading rule.

## 2. Ranked shortlist

| Rank | Idea | Escape route from the self-check loop | Strength of evidence | Main risk |
|---|---|---|---|---|
| **1** | **Hidden-structure probabilistic forecasting of event counts**, a program graded on sealed future periods by log score relative to the Bayes-optimal ceiling. Domain: claims, admissions or incident counts across many units. Hidden: a switching *dispersion* regime plus cross-unit common shocks. Neither shifts the mean, so per-unit residual checks look clean. | Hidden structure + self-check confirms the default | **Strongest**: the only statistics mechanism with GPT 0/17 and Opus below 50% | Mechanism similar to foraging (the novelty comment can be handled through domain and structure); the ceiling-relative thresholds need careful MC calibration |
| **2** | **Exact far-tail p-values of Roy's largest-root test** (real Wishart / MANOVA, p ≤ 20, p-values 1e-8 to 1e-14, relative tolerance about 1e-3) | Precision wall + derivation wall (de Bruijn–Chiani Pfaffian, catastrophic cancellation) | Novel in TB-Science; mechanism plausible but **untested** | GPT-6-max may know Chiani/rootWishart and do exact arithmetic with the stdlib `fractions`/`decimal`; a "precision race" objection |
| 3 | GARCH/Kesten extremes (κ, Goldie C, extremal index) | Misconceived reference + precision | Sanity-checked: empirical θ off by 0.01–0.05 | GPT-6 likely knows the tail-process formula; the trap is mild near κ ≈ 2 |
| 4 | Lean 4 Pólya recurrence | Formal proof | The most reliable breaker in general | Days of oracle-proof work, a 5–8 GB Mathlib image, likely classed as formal mathematics, not statistics |
| 5 | Weak-signal discovery with honest FDR (latent factor) | Self-check misleads | Symbolic-regression mechanism | Strong agents know factor-adjusted FDR and knockoffs |

Rejected:

- every inference idea whose model the agent can simulate (`candidates_v1.md` §8–§17);
- tandem-queue rare events (exactly solvable);
- best-arm identification;
- MSM / time-varying confounding (known g-methods).

## 3. Recommendation: run concept trials before any full build

Each of the last three designs cost hours to build before a blind trial showed it was solvable.
The cheaper order is:

1. **Mini prototypes** (about 1–2 h each) of ideas 1 and 2:
   - **Idea 1:** a generator with the hidden structure; check that (a) the default model looks
     healthy, (b) its ceiling-relative log score fails, and (c) a structure-aware model passes.
   - **Idea 2:** compute high-precision truth for about 10 instances by two independent routes;
     check how far Tracy–Widom, saddlepoint and float64-Chiani are from it.
2. **Concept blind trials:** a quick and a careful Opus agent per idea, in sandboxes outside the
   repo so that CLAUDE.md cannot leak hints. **Kill any idea whose careful trial passes.**
3. Build the survivor fully, then run ≥ 6 blind rollouts per family-proxy before upload (survey
   §6.9).
