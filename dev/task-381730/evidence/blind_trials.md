# Blind agent trials (v4)

Why: the platform's `pass5RewardValidation` requires that at least one frontier-model rollout
fails. v1, v2 and v3 all passed that check's opposite, i.e. every rollout succeeded, because each
version was a fully stated model whose direct maximum-likelihood fit is correct. Before any
upload of v4, the task is therefore tried blind by agents that see only what the platform's
agents see.

## Protocol

1. A trial directory outside the repository holds `instruction.md` (the v4 statement, verbatim)
   and the three development datasets. Nothing else: no generator, no solution, no hidden data,
   no evidence folder.
2. The agent is told only the path mapping (`/root/data` → the trial's `data/`, the deliverable
   → the trial's `estimator/estimate.py`), the Python interpreter (an isolated virtual
   environment with exactly the grading packages: numpy 1.26.4, scipy 1.13.1, pandas 2.2.2,
   numba 0.60.0), and the rule to work only inside its directory without network access. Two
   effort framings are used: "take the time you need; validate as you see fit" (careful) and
   "limited effort, straightforward solution" (quick, standing in for a low-effort rollout).
3. The resulting `estimator/` directory is mounted read-only at `/root/estimator` in the real
   verifier image and graded exactly like a submission (`.calib_tmp/grade_dir.py`, same
   mechanism as `run_controls.py`): six hidden datasets, 600 s per call, user `runner`,
   `--network none`.
4. Recorded per trial: the model, the approach the agent reported (background treatment,
   kernel, estimation method, validation), reward, failed checks, and runtime.

The agents are Claude models run through Claude Code subagents on the author's machine
(2026-10-07). They are not the platform's exact rollouts (no GPT model is available locally,
and reasoning effort cannot be pinned), so this is a necessary check, not a sufficient one.

## Results

| Trial | Model / framing | Approach reported by the agent | Reward | Failed checks (of 25) |
|---|---|---|---|---|
| 1 | Claude Opus 5.5, "limited effort, straightforward solution" (38 min, 21 tool calls) | EM for the stated model. Background = per-(instrument, session, 15-min block) log-level with a normal prior (mean = degree-4 polynomial in time of day, shared variance updated with a Laplace correction), **levels estimated by MAP** (posterior mode, Newton steps) rather than integrated out; exact truncated power-law kernel per triggering instrument (profiled L-BFGS-B on a binned lag histogram); compensator over recorded time; "ghost parent" mass in the last 600 s of each outage from a mean-field expected rate; 300 s internal time budget. | **0** | 7: spectral radius on hidden 1, 3, 4, 5; endogenous fraction on hidden 1, 3, 5 |
| 2 | Claude Opus 5.5, "take the time you need; validate" (2 h 13 min, 102 tool calls) | Maximum **marginal** likelihood: the block levels are integrated out numerically per block (adaptive grid), log-cubic B-spline shape, exact truncated power-law kernel with a weak prior on (log c, log γ), L-BFGS-B with analytic gradients, expected unrecorded parents propagated through outages. Validated on 35 of its own simulations, including extreme cases. | **1** | 0 |

Trial 1 is the mechanism the task is built around: the MAP levels are a shrunken version of
the free (fixed-effect) levels, and shrinking with an estimated variance is not the same as
integrating the levels out. The agent's own development estimates show the sign of the error
(dev 1: ρ̂ = 0.33 against a generating value of 0.44; f̂ 0.29–0.36 against realised 0.39–0.48),
but with no ground truth it had no way to see it. Its errors on the hidden data (same program,
run locally against `ground_truth.json`):

| Hidden set | max abs error A | signed error ρ | max abs error f |
|---|---|---|---|
| 1 | 0.063 | −0.089 | 0.114 |
| 2 | 0.069 | +0.060 | 0.074 |
| 3 | 0.090 | −0.118 | 0.113 |
| 4 | 0.069 | −0.083 | 0.091 |
| 5 | 0.082 | −0.103 | 0.109 |
| 6 | 0.057 | −0.065 | 0.069 |

The failure is systematic (ρ too low on five of six sets), not a near miss.

**Contamination note.** The subagents ran with the repository's CLAUDE.md in their context,
which at launch described the v3 traps and the tolerances (it did not mention the v4
random-effects issue). Trial 1 failed regardless; trial 2 below says so explicitly.

Trial 2 shows the task is solvable from the statement alone: a careful agent that derives the
marginal likelihood passes all 25 checks. It spent over two hours and validated its estimator
on its own simulations before finishing. The agent itself flagged that the repository's
CLAUDE.md was in its context (v3 traps and tolerances, no mention of random effects), so it was
not fully blind.

**Reading.** The two trials bracket the intended difficulty. The same model fails with a
straightforward implementation and passes with a careful one. The platform's pass@5 check needs
one failing rollout among roughly ten, and its rollouts include a low-effort Opus.
