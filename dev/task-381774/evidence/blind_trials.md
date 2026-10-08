# Blind agent trials

Why: the platform's `pass5RewardValidation` requires at least one frontier-model rollout to
fail. The first upload of this task failed that check, because every rollout of
`openai/gpt-6-sol [max]` and `anthropic/claude-opus-5-5 [low]` reached reward 1. Before every
re-upload the task is therefore tried blind by agents that see only what the platform's agents
see.

## Protocol

1. A trial directory outside the repository holds `instruction.md` (the statement verbatim, with
   the paths mapped) and the three development datasets. Nothing else: no generator, no
   solution, no hidden data, no evidence folder.
2. The agent is given only the path mapping, an isolated Python environment with exactly the
   grading packages (numpy 1.26.4, scipy 1.13.1, pandas 2.2.2, numba 0.60.0), and the rule to
   work only inside its directory without network access. Two framings are used:
   - "limited effort, straightforward solution" (quick), standing in for a low-effort rollout;
   - "take the time you need; validate as you see fit" (careful).
3. The resulting `estimator/` directory is graded exactly like a submission: it is mounted
   read-only at `/root/estimator` in the real verifier image (`--network none`, user `runner`,
   six hidden datasets, 600 s per call).

The agents are Claude Opus 5.5 subagents run on the author's machine (2026-10-07/08). No GPT
model is available locally, and reasoning effort cannot be pinned, so this is a necessary check,
not a sufficient one.

## Results

| Trial | Statement / data | Framing | Approach reported by the agent | Reward on the hidden data of its version |
|---|---|---|---|---|
| A | intermediate version: smooth multi-week component stated, constant noise | quick (24 min, 15 tool calls) | 30-minute block RV from 1-minute returns, rolling 21-day noise correction, variogram up to 5 days fitted with block-averaged fOU + nugget + `C k²` (smooth component) | **1** (errors ≤ 0.064) |
| B | same as A | careful | stopped after about 5 h without a result, when the design changed | — |
| C | **final**: smooth multi-week component and day-to-day varying noise stated | quick (45 min, 50 tool calls) | cross-variogram of two interleaved halves of 5-minute returns (error-free variogram), per-day multiplicative noise correction, exact block-averaged fBm variogram fitted at lags of 1–2 days | **1** (errors +0.038, −0.006, +0.001, +0.061, +0.034, −0.028; passes 0.09) |
| D | final | careful (about 1 h 50 min, 55 tool calls) | per-day Gaussian MLE of integrated variance and MA(1) noise, 65-minute block levels, parametric bootstrap of the within-day error correlation, band-limited Whittle of the block-averaged aliased fOU spectrum plus the bootstrap error spectrum (periods below 7 and 15 days, averaged) | **0 at the final tolerance 0.09** (errors +0.058, +0.013, +0.077, +0.020, +0.048, **+0.094**: systematically high); 1 at 0.10 |

Agent A's program, unmodified, is the `quick_trial` control. On the final hidden data it fails
(`control_results.json`). In calibration it fails 94% of replicates at 0.09: the day-to-day varying noise
breaks its one-minute processing by +0.5 on the noise datasets.

## Reading

- **The final version defeats every program that solved earlier versions.** That includes
  agent A's program and the careful blind agent's program for the first version
  (`fullband_block`, which misses the multi-week datasets by +0.11 to +0.22). It also defeats
  the textbook methods.
- **Fresh agents that read the final statement split.**
  - The quick agent C found both remedies itself: short lags only, and sparse sampling with a
    per-day noise correction. It passes, with errors up to 0.061.
  - The careful agent D built an elaborate per-day noise model and bootstrap. It is
    systematically biased upward and fails hidden 6 at the calibrated tolerance (+0.094 against
    0.09).
- The tolerance was set from the calibration, not from the trials (`calibration.md`): 0.09 is
  the smallest value at which both main correct methods pass every replicate.
- Agent D's run also force-killed every python process on the machine (`taskkill /IM
  python.exe`), against the sandbox rule. No calibration rows were lost: each half of the
  calibration resumes, and both halves completed.
- Every verdict-changing feature of the data must be stated in the instruction (reviewer rule),
  and a competent agent models what is stated. Whether a pass5 rollout fails therefore depends
  on rollouts that, like agents A and D, mishandle the day-to-day varying noise or the small
  scales. Three of the four agent programs written for this task family (A, D and the first
  version's careful program) fail the final version; only C passes.
