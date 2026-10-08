# Data provenance

All data in this task is **synthetic**, produced by `generate_data.py` in this folder with
fixed seeds. No external or licensed data is used. Regenerate everything with:

```
python3 dev/task-381730/provenance/generate_data.py   # writes tasks/task-381730/{environment,tests}/data
```

| Output | Contents | Visible to agent |
|---|---|---|
| `environment/data/dataset_{1,2,3}/` | development datasets (`events.csv`, `sessions.csv`, `outages.csv`) | yes |
| `dev/task-381730/provenance/dev_truth.json` | ground truth of the development datasets | no (not in any image) |
| `tests/data/hidden_{1..6}/` | hidden grading datasets (`hidden_events.csv`, `hidden_sessions.csv`, `hidden_outages.csv`; the verifier hands them to the estimator under the standard names) | no (verifier image only, root-only permissions) |
| `tests/data/ground_truth.json` | ground truth of the hidden datasets | no (verifier image only, root-only permissions) |

## Forward model

Each dataset is a 3-type linear Hawkes process observed for 20 consecutive trading days.

- **Sessions.** Day `d` opens at `d*86400 + 34200` s (09:30) and closes 23400 s later (16:00).
  The intensity is zero outside sessions. Children that would fall after the close are never
  born, so excitation does not carry over between days.
- **Background.** `mu_i(t) = L[d, b, i] * m_i * s_i(tau)`, where `tau` is the time since the
  open and `s_i(tau) = (1 + depth_i x^2 + skew_i x) / (1 + depth_i/3)` with `x = 2 tau/23400 - 1`.
  This is the intraday U/J-shaped activity profile of equity order flow. It has mean 1 over the
  session, its **shape** is identical on every day, and its open-or-close to midday ratio is
  between about 2.5x and 10x. `L[d, b, i]` is an **activity level** that is constant over each
  15-minute block `b` of session `d` (26 blocks per session) and is drawn independently for
  every (day, block, instrument) cell from a lognormal distribution with mean 1 and
  log-standard-deviation `lev_sd` (0.4–0.55 by dataset, i.e. typical swings of ±40–70%).
  This is a stylised version of the intraday activity regimes of order flow (news arrivals,
  liquidity shocks): a doubly stochastic (Cox) background underneath the Hawkes excitation.
  The realised levels are written to the truth files as `cell_level[day][block][instrument]`.
- **Excitation.** Kernels `A[i,j] * g_j(s)`. `A[i,j]` is the expected number of type-i children
  of one type-j event. `g_j` is the reaction-delay density of children of type-j events, a
  **truncated power law (Lomax)**: `g_j(s) ∝ (1 + s/c_j)^-(1+γ_j)` on `0 ≤ s ≤ 600 s`, with
  `c_j` = 1–10 s and `γ_j` = 0.4–0.9. Most reactions come within seconds, but a heavy tail reaches
  out to 10 minutes. This is the shape reported for order-flow Hawkes kernels (Bacry, Dayri &
  Muzy 2012; Hardiman, Bercot & Bouchaud 2013).
- **Recording outages.** For each dataset, 10–40 minute intervals inside sessions add up to
  5–15% of session time. During an outage the process keeps running: events occur and trigger
  children, but they are not written to `events.csv`. The outage intervals are listed in
  `outages.csv`.
- **Timestamps** are rounded to 1 ms.

Simulation uses the cluster representation. Background events are drawn by thinning an
inhomogeneous Poisson process whose rate is the cell level times the profile. Each event then
spawns `Poisson(A[i,j])` type-i children with truncated-Lomax delays (inverse-CDF sampling),
recursively. Every event therefore carries a flag recording whether it was triggered.

## Ground truth

- `branching_matrix` and `spectral_radius` are the generating parameters, known by
  construction.
- `endogenous_fraction[i]` is the **realised** share of recorded type-i events whose flag
  says "triggered". This share counts events triggered by parents that fell inside an outage.

## Parameter sets and deliberately injected difficulties

| Dataset | rho(A) | lev_sd | Design purpose |
|---|---|---|---|
| dev 1 | 0.44 | 0.45 | moderate mutual excitation, strong U-shape |
| dev 2 | 0.59 | 0.40 | strong self-excitation, mild/skewed shape |
| dev 3 | 0.25 | 0.50 | instrument 1 has no excitation in or out; 12% outages |
| hidden 1 | 0.45 | 0.50 | moderate, mixed cross-excitation |
| hidden 2 | 0.63 | 0.40 | strong self-excitation, slow kernel (c = 8 s) on instrument 2 |
| hidden 3 | 0.50 | 0.55 | instrument 2 is pure background with a very steep profile; strongest level swings |
| hidden 4 | 0.22 | 0.45 | weak excitation under the steepest intraday profiles and the most events |
| hidden 5 | 0.44 | 0.50 | J-shaped (open-heavy) profile, 15% outages |
| hidden 6 | 0.45 | 0.40 | cyclic cross-excitation (0→1→2→0), weak self-excitation |

Injected confounds:

0. **Activity levels on 15-minute cells (the v4 crux).** The model is fully stated, and its
   natural maximum-likelihood implementation puts one free parameter on each of the ~1560
   (session, block, instrument) cells, with about 13 recorded events per cell. That is a
   Neyman–Scott incidental-parameter problem: the free levels absorb part of the excitation,
   the fitted kernel tail is cut short, and the branching ratios come out 0.05–0.13 too low in
   spectral radius. The consistent estimator treats the levels as what the instruction says
   they are, independent lognormal draws, and integrates them out of the likelihood (random
   effects / marginal likelihood). Ignoring the within-session level changes instead (one level
   per session, the v3 oracle) reads the busy cells as self-excitation and over-estimates ρ by
   0.05–0.45.
1. The time-of-day background produces clustering that a constant-background model attributes
   to excitation. This is the Filimonov–Sornette "reflexivity" bias.
2. Recording outages bias any likelihood that treats unrecorded time as event-free.
3. Heavy-tailed reaction delays: a single-exponential kernel cannot represent both the
   near-immediate reactions and the minutes-long tail. It systematically **under-estimates** the
   branching ratio and the endogenous fraction. This is the effect behind the "critical
   reflexivity" finding of Hardiman, Bercot & Bouchaud (2013). The instruction states the
   family, so an exponential kernel is a contradiction of the statement rather than a trap.

## History

- v1: exponential kernels, identical days. v2: truncated power-law kernels. v3: market-wide
  session activity levels. All three were solved by frontier models under the platform's
  pass@5 check, because each version was a fully stated model whose straightforward MLE is
  correct.
- v4 (this version): the activity level varies on 15-minute cells with a stated random-effect
  distribution. The straightforward MLE of the stated model is now biased; the difficulty is in
  doing the stated thing right.
