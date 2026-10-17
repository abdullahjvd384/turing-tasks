# Blind agent trials (v5)

Why: the platform's `pass5RewardValidation` now requires that **every** model in the roster
(`openai/gpt-6-sol [max]`, `anthropic/claude-opus-5-5 [low]`) is broken. v4 failed that check
(run #38013, 2026-10-10): GPT-6 was broken, Opus [low] reached reward 1. v4 stated the
background model exactly (iid lognormal levels on 15-minute blocks), so a careful agent could
simulate it, see the Neyman–Scott bias and integrate the levels out. v5 hides the *form* of the
activity-level process (it is a persistent regime process in the data) and states the metric
and the tolerances. Before upload, v5 was tried blind.

## Protocol

1. A trial directory outside the repository holds
   `instruction.md` (the v5 statement, verbatim) and the three development datasets. Nothing
   else: no generator, no solution, no hidden data, no evidence.
2. The agent is told only the path mapping (`/root/data` → the trial's `data/`, the
   deliverable → the trial's `estimator/estimate.py`), the Python interpreter (an isolated
   virtual environment with exactly the grading packages), to work only inside its directory,
   no network, and to ignore any project notes in its context. The repository's CLAUDE.md
   section describing this task was removed for the duration of the trials, so the agents had
   no description of v4 or v5 (the earlier v4 trials had been contaminated by it).
3. The resulting `estimator/` directory is mounted read-only at `/root/estimator` in the real
   verifier image and graded exactly like a submission (same mechanism as `run_controls.py`):
   six hidden datasets, 600 s per call, 2 CPUs, 4 GB, user `runner`, `--network none`.

The agents are Claude Opus 5.5 subagents on the author's machine (2026-10-10). They are not the
platform's exact rollouts (no GPT model is available locally).

## Results

| Trial | Model / effort / framing | Approach reported by the agent | Reward | Failed checks (of 25) |
|---|---|---|---|---|
| 1 | Claude Opus 5.5, **effort low**, neutral framing (17 min, 10 tool calls) | EM; background = free level per (session, **1-hour block**, instrument) × 30-min time-of-day shape (fixed effects); exact truncated power-law kernel (Nelder–Mead every 10 iterations); outages filled with pseudo-parents at the session's observed rate. Validation: "minimal — no synthetic data with known truth", only end-to-end and format checks. | **0** | 6: branching matrix on hidden 3 and 4; spectral radius on hidden 4 and 6; endogenous fraction on hidden 3 and 4 |
| 2 | Claude Opus 5.5, default effort, "take the time you need; validate" (3 h 45 min, 79 tool calls) | Bayesian data augmentation (MCMC): latent parents incl. unrecorded outage parents (mean-field); exact kernel by Metropolis with A integrated out; background exp(f(time of day) + x(t)) on 50-s cells with x a **latent Gaussian AR(1) (log-OU) activity process**, integrated out with block Crank–Nicolson moves; 2 chains × 2400 sweeps, soft time limit 380 s. Validation: ~60 fits on its own simulator covering log-OU, 5/15-min blocks, random blocks, two-state switching and gamma-type activity; checked the dev data for clock-aligned jumps (none found) and concluded the activity is a persistent process. | **1** | 0 (grading took 2,423 s, ≈400 s per hidden set) |

## Reading

The two trials bracket the intended difficulty. The low-effort run (the configuration of the
roster's Opus [low]) assumed a convenient block background, did not check it, and failed on
three of six hidden sets. The careful run diagnosed the structure from the data (it tested
block models against persistent ones and looked for clock-aligned jumps), modelled a persistent
latent level, and passed. This shows the task is solvable from the statement alone, and that
the deciding step is discovering the form of the background, not implementing a stated model.

The careful agent did not reproduce the generating process (a Markov jump process); it used a
log-Gaussian AR(1), which matches the `lgcp_ar1` positive control: the verdict depends on
modelling persistence, not on guessing the exact form.

Residual risk: a GPT-6 [max] rollout that behaves like trial 2. GPT-6 [max] was broken by v4
(spectral radius and endogenous fractions off on several sets, a timeout on hidden_4), and v5
removes the route that solved v4 (iid block random effects now fails every replicate).
