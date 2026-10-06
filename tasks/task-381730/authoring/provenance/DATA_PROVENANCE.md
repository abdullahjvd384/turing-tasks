# Data provenance

All data in this task is **synthetic**, produced by `generate_data.py` in this folder with
fixed seeds. No external or licensed data is used. Regenerate everything with:

```
python3 authoring/provenance/generate_data.py <task_dir>
```

| Output | Contents | Visible to agent |
|---|---|---|
| `environment/data/dataset_{1,2,3}/` | development datasets (`events.csv`, `sessions.csv`, `outages.csv`) | yes |
| `authoring/provenance/dev_truth.json` | ground truth of the development datasets | no (not in any image) |
| `tests/data/hidden_{1..6}/` | hidden grading datasets (`hidden_events.csv`, `hidden_sessions.csv`, `hidden_outages.csv`; the verifier hands them to the estimator under the standard names) | no (verifier image only, root-only permissions) |
| `tests/data/ground_truth.json` | ground truth of the hidden datasets | no (verifier image only, root-only permissions) |

## Forward model

Each dataset is a 3-type linear Hawkes process observed for 20 consecutive trading days.

- **Sessions.** Day `d` opens at `d*86400 + 34200` s (09:30) and closes 23400 s later (16:00).
  The intensity is zero outside sessions. Children that would fall after the close are never
  born, so excitation does not carry over between days.
- **Background.** `mu_i(t) = L_d * m_i * s_i(tau)`, where `tau` is the time since the open and
  `s_i(tau) = (1 + depth_i x^2 + skew_i x) / (1 + depth_i/3)` with `x = 2 tau/23400 - 1`. This is
  the intraday U/J-shaped activity profile of equity order flow. It has mean 1 over the session,
  its **shape** is identical on every day, and its open-or-close to midday ratio is between about
  2.5x and 10x. `L_d` is a **market-wide session activity level**, `exp(N(0, day_sd²))`
  renormalised to mean 1 over the 20 days, with `day_sd` between 0.35 and 0.55 by dataset.
  Day-to-day volume swings of ±40–60% are typical of equity markets. The levels are written to
  the truth files as `session_level`.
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
inhomogeneous Poisson process. Each event then spawns `Poisson(A[i,j])` type-i children with
truncated-Lomax delays (inverse-CDF sampling), recursively. Every event therefore carries a flag recording
whether it was triggered.

## Ground truth

- `branching_matrix` and `spectral_radius` are the generating parameters, known by
  construction.
- `endogenous_fraction[i]` is the **realised** share of recorded type-i events whose flag
  says "triggered". This share counts events triggered by parents that fell inside an outage.

## Parameter sets and deliberately injected difficulties

| Dataset | rho(A) | Design purpose |
|---|---|---|
| dev 1 | 0.44 | moderate mutual excitation, strong U-shape |
| dev 2 | 0.59 | strong self-excitation, mild/skewed shape |
| dev 3 | 0.25 | instrument 1 has no excitation in or out; 12% outages |
| hidden 1 | 0.45 | moderate, mixed cross-excitation |
| hidden 2 | 0.63 | strong self-excitation, slow kernel (200 s) on instrument 2 |
| hidden 3 | 0.50 | instrument 2 is pure background with a very steep profile |
| hidden 4 | 0.22 | weak excitation under the steepest intraday profiles. A constant-background fit reads most of the seasonality as excitation |
| hidden 5 | 0.44 | J-shaped (open-heavy) profile, 15% outages |
| hidden 6 | 0.45 | cyclic cross-excitation (0→1→2→0), weak self-excitation |

Injected confounds:
0. Session activity levels: a busy day has more events everywhere. A model with one background
   profile shared by all sessions reads the excess as self-excitation. In v3 calibration this
   over-estimates ρ by 0.15–0.52. The standard fix is the multiplicative "intraday shape × daily
   level" decomposition (Andersen & Bollerslev 1997).
1. The time-of-day background produces clustering that a constant-background model attributes
   to excitation. This is the Filimonov–Sornette "reflexivity" bias.
2. Background flexibility that is not pooled across sessions absorbs genuine excitation.
3. Recording outages bias any likelihood that treats unrecorded time as event-free.
4. Heavy-tailed reaction delays: a single-exponential kernel cannot represent both the
   near-immediate reactions and the minutes-long tail. It systematically **under-estimates** the
   branching ratio (spectral radius 0.05–0.15 too low) and the endogenous fraction. This is the
   effect behind the "critical reflexivity" finding of Hardiman, Bercot & Bouchaud (2013).
