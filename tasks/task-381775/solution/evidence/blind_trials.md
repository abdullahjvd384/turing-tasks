# Blind agent trials

**Protocol.** Each agent is given only a sandbox with the brief (the facts of `instruction.md`,
same contract, same tolerance), the three development literatures and an empty estimator
directory. It runs Python in an isolated environment with exactly the grading-time packages, may
not read anything outside the sandbox and has no network. Its final `estimate.py` is then graded
by the real verifier image on the hidden literatures (the official `tests/test.sh` pass, plus a
raw pass that records each estimate). Agent: Claude Opus 5.5; "quick" = effort low with the
framing "work efficiently", "careful" = effort high with the framing "validate thoroughly; the
check is strict". Errors are estimate minus truth; the tolerance is 0.040 (0.045 in the brief
of design 2).

## Current design (design 4: the graded data of this upload)

| Trial | Approach (from its own report and program) | Errors hidden_1 … hidden_6 | Reward |
|---|---|---|---|
| quick_v4 (13 min, 10 tool calls) | G free on an 81-point grid; p a step function at fixed cut points ±2.58, ±1.96, ±1.645, ±1, 0, 3.5; its checks simulated only step functions at its own cut points | −0.005, **+0.130**, −0.028, +0.032, **+0.066**, **+0.052** | **0** |

No careful (effort high) trial was run on design 4. Instead, the program of the careful trial
that passed design 3 (careful_v3, below) was re-run on fresh replicates of every design-4 hidden
parameter set (same seeds for it and for the reference):

| Set | careful_v3's program, 3 replicates | reference, same data |
|---|---|---|
| hidden_1 | −0.018, 0.000, −0.004 | −0.026, −0.009, −0.009 |
| hidden_2 | +0.008, +0.014, +0.009 | +0.021, −0.007, −0.002 |
| hidden_3 | −0.017, +0.005, −0.007 | −0.014, +0.009, −0.002 |
| hidden_4 | **+0.083, +0.103, +0.075** | (reference calibration: SD 0.013, worst 0.029 over 20) |
| hidden_5 | −0.020, **+0.134, +0.070** | (reference calibration: SD 0.010, worst 0.027 over 20) |
| hidden_6 | **+0.049**, +0.020, +0.013 | −0.003, +0.001, −0.010 |

It fails every replicate. Its structure search keeps a G free on a fine grid; on a moderate
smooth rise of p the free G absorbs the rise, the best additional term of p falls below its
likelihood-ratio threshold, and it reports the mean with no selection correction (verbose log of
one such fit: best addition LR 11.8 < 20, stop). For the reference's normal-mixture G the same
rise is worth 229–251 BIC points.

## Earlier designs (why the data look as they do)

| Trial | Design | Errors hidden_1 … hidden_6 | Reward | What it showed |
|---|---|---|---|---|
| quick_v1 | 2 (one law of standard errors for every literature) | −0.021, +0.015, +0.009, −0.014, +0.046, +0.013 | 0 (by 0.001) | it read a common law of s off the development files and used the joint likelihood of (y, s); since design 3 every literature has its own law, stated as not given |
| quick_v3 | 3 | +0.060, +0.089, −0.004, −0.035, −0.009, −0.061 | 0 | a fine sieve for both functions; its own simulation showed +0.068 on a smooth p and it stopped |
| careful_v3 (8.9 h, 205 tool calls) | 3 | +0.002, +0.000, +0.000, −0.013, +0.000, −0.001 | **1** | plateaus and transitions for p, free G, structure search: every design-3 form lay inside its family; design 4 adds moderate smooth selection, which a free G absorbs |

Interim programs of two design-3 trials (quick_v2, careful_v2), saved before the agents had
finished, scored 0 (careful_v2: hidden_2 +0.137).
