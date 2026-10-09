# Project log — slot #382828: concept "exact far-tail p-values of the largest eigenvalue" (DROPPED)

The idea came from the 2026-10-09 idea research (`docs/task-381775/idea-research/SYNTHESIS.md`,
rank 2). The author asked to prototype it as #382828 and to drop it if a blind agent passes.

## Prototype (2026-10-09)

**Truth.** `dev/task-382828/evidence/truth.py` implements de Bruijn's Pfaffian identity at 60 digits
(mpmath, in a separate environment, never shown to agents): `P(l_max <= x) = sqrt(det A(x) /
det A(hi))`. It covers the real Wishart and MANOVA (Roy's largest root) ensembles.

Independent checks:

| Check | Result |
|---|---|
| p = 1 against the exact χ² / Beta tails | 1e-31 relative |
| p = 2 against direct 2-D integration of the joint eigenvalue density | 1e-35 relative |
| p = 5–6 against Monte Carlo (2e5 samples) | within about 1σ |

**Precision wall** (`float64_exact.py`). The same exact identity in double precision gives:

- relative error 2e-7 at a true p-value of 2e-8;
- relative error 0.21 at 5e-12;
- a **negative** value at 7e-13.

This confirms the wall in double precision.

## Concept blind trial: the QUICK agent passed, so the idea is DROPPED

The sandbox was outside the repo (`C:/Users/abdul/roy_trials/quick`). The brief gave exact ensemble
definitions, a relative tolerance of 1e-3, and 8 hidden instances with p-values from 1e-14 to 1e-6.

The Claude Opus agent, framed as "limited effort", finished in about 5 minutes of tool time:

- method: de Bruijn/Chiani Pfaffian;
- exact recursions for the matrix entries;
- the stdlib `Decimal` at 250 digits.

Graded against the truth on the two completed hidden cases:

| Case | Relative error |
|---|---|
| MANOVA p = 3, p-value 1.0e-8 | **2.5e-15** |
| MANOVA p = 5, p-value 1.0e-11 | **4.1e-15** |

Both are far inside the 1e-3 tolerance. The program is saved unmodified in
`dev/task-382828/evidence/blind_trials/quick_v1/pvalue.py`.

**Conclusion.** Strong models know the exact algorithm, and they beat the precision wall with the
standard library's arbitrary-precision `Decimal`. A low-effort agent passes, so the both-must-fail
criterion cannot be met.

The careful trial and the hidden-instance generation were stopped to save quota; a careful agent
cannot do worse than the quick one here. My own hidden case 3 had a bisection failure (its truth came
out 0.0); that is irrelevant after the drop.

**Lesson.** A "precision wall" is no barrier when arbitrary precision is in the standard library
(`decimal`, `fractions`) and the exact method is published.
