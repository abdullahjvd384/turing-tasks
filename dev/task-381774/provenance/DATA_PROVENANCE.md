# Data provenance

All data in this task is **synthetic**, produced by `generate_data.py` in this folder with fixed
seeds. No external or licensed data is used. Regenerate everything with:

```
python3 dev/task-381774/provenance/generate_data.py   # writes tasks/task-381774/{environment,tests}/data
```

The shipped files were generated in the verifier image (Linux, Python 3.11, numpy 1.26.4,
scipy 1.13.1). The gzip header carries `mtime=0`, so regeneration on that stack is
byte-identical. (On other platforms a handful of prices that sit on a rounding tie after
`exp()` can differ by one cent; that does not affect the ground truth.)

| Output | Contents | Visible to agent |
|---|---|---|
| `environment/data/dataset_{1,2,3}/prices.csv.gz` | development datasets | yes |
| `dev/task-381774/provenance/dev_truth.json` | ground truth of the development datasets | no (not in any image) |
| `tests/data/hidden_{1..6}/hidden_prices.csv.gz` | hidden grading datasets (the verifier hands each to the estimator as `prices.csv.gz`) | no (verifier image only, root-only permissions) |
| `tests/data/ground_truth.json` | ground truth of the hidden datasets | no (verifier image only, root-only permissions) |

Each dataset is 3780 trading days (15 years) × 391 one-minute prices (09:30–16:00).

## Forward model

Time unit: one trading day. The volatility clock runs in trading time only (09:30–16:00); the
overnight period takes no time.

- **Rough component.** `Y` is a stationary fractional Ornstein–Uhlenbeck process,
  `dY = −κ Y dt + η dW^H`. The fBm increments are exact (Davies–Harte circulant embedding) on
  the one-minute grid, and the drift is applied by the exact AR(1) recursion
  `Y_{k+1} = e^{−κ dt} Y_k + η ΔW^H_k`. A burn-in of `min(4/κ, 3000)` days is discarded.
- **Smooth multi-week component.** `Z(t) = a Σ_j e_j exp(−(t − j)² / (2 z_w²))`: iid N(0, 1)
  knots `e_j` at every day start, convolved with a Gaussian bump of width `z_w` trading days
  (computed exactly on the one-minute grid by FFT convolution), scaled by the exact stationary
  standard deviation to `z_sd`. Its paths are infinitely differentiable, its spectrum is
  `∝ exp(−ω² z_w²)`, so it carries no power at periods shorter than about two weeks, and its
  correlation at lag ℓ days is `exp(−ℓ² / (4 z_w²))`. `Z` is independent of `Y` and is drawn
  from a child random stream spawned from the dataset's seed sequence, so the other draws are
  unchanged; with `z_sd = 0` a dataset is identical to one without the component.
- **Log-volatility** `X = Y + Z`. Its small-scale roughness is that of `Y`:
  `E(X_{t+δ} − X_t)² ≈ C δ^{2H}` as `δ → 0` (the increments of `Z` are `O(δ)`).
- **Spot volatility.** `σ(t) = σ0 · s(τ) · exp(X_t)`, with the intraday variance profile
  `s(τ)² = (1 + depth·x² + skew·x)/(1 + depth/3)`, `x = 2τ − 1`. This is a U- or J-shape with
  mean 1, identical every day.
- **Efficient price.** Within a day, one-minute log returns are `σ(t)·√dt·N(0,1)` plus
  compound-Poisson jumps (`Poisson(λ_J)` per day at uniform minutes, sizes `N(0, (c_J σ0)²)`).
  Between days the log price moves by `N(0, (c_night σ0)²)` (overnight return).
- **Observation.** `price = round(exp(log P + ε), 2)`, where `ε` is microstructure noise and
  prices are rounded to the cent. Within day d, `ε ~ iid N(0, ω_d²)`. The noise level changes
  from day to day in three hidden sets and one dev set: `log(ω_d / ω)` is uniform on
  `[−h, h]` with `h = 0.35`, so the noisiest day is about twice as noisy as the quietest. It is
  rescaled so that `E[ω_d²] = ω²`, and it is drawn from its own child random stream. With
  `h = 0` the noise is constant. All prices stay above $100.

`η` is set from a target standard deviation `sd1` of the lag-1 change of the daily average of
`2Y` (`η = sd1 / (2 √φ_H(1))`), so every dataset has a realistic day-to-day volatility of
volatility.

## Ground truth

`hurst` is the generating `H`, known by construction. `eta`, `kappa`, `z_sd` and `z_w` are stored
for information only and are not graded (`noise_level_log_halfwidth` = h).

## Parameter sets

| Dataset | H | κ (1/day) | η | Z s.d. | Z width (days) | noise ω | noise varies by day (h) | σ0 | jumps/day | s.d. log daily IV | Trap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dev 1 | 0.10 | 0.003 | 0.316 | 0.45 | 10 | 1.5e-4 | — | 1.1% | 0.10 | 1.08 | multi-week component |
| dev 2 | 0.20 | 0.006 | 0.211 | — | — | 1.6e-4 | 0.35 | 0.9% | 0.15 | 0.67 | day-varying noise |
| dev 3 | 0.06 | 0.002 | 0.392 | 0.35 | 15 | 2.0e-4 | — | 1.2% | 0.05 | 0.88 | slower multi-week component |
| hidden 1 | 0.04 | 0.001 | 0.471 | 0.50 | 8 | 1.5e-4 | — | 1.0% | 0.10 | 1.16 | multi-week component (very rough) |
| hidden 2 | 0.09 | 0.002 | 0.352 | 0.45 | 12 | 1.8e-4 | — | 1.2% | 0.12 | 1.21 | multi-week component (empirical H) |
| hidden 3 | 0.12 | 0.003 | 0.274 | — | — | 2.0e-4 | 0.35 | 0.9% | 0.20 | 0.66 | day-varying noise, frequent jumps |
| hidden 4 | 0.18 | 0.004 | 0.227 | 0.50 | 8 | 1.5e-4 | — | 1.1% | 0.08 | 1.21 | multi-week component (fast) |
| hidden 5 | 0.22 | 0.006 | 0.196 | — | — | 1.7e-4 | 0.35 | 1.0% | 0.10 | 0.77 | day-varying noise |
| hidden 6 | 0.26 | 0.008 | 0.178 | — | — | 1.6e-4 | 0.35 | 1.2% | 0.10 | 0.78 | day-varying noise, least rough |

Each hidden set carries one of the two traps. Combining them in one dataset was tried and
dropped: the correct estimators lose too much precision there (a 0.18-set with both traps gave
the reference errors up to +0.6).

## Deliberately injected difficulties

1. **Multi-scale log-volatility.** A smooth component that moves over a few weeks sits on top of
   the rough one. A model that forces a single fOU onto all scales reads the multi-week variation
   as smoothness, so `H` comes out too high (+0.1 to +0.25 on 30-minute block proxies, +0.2 to
   +0.6 on daily proxies). Roughness is a small-scale property and must be estimated from the
   small scales (Bennedsen, Lunde & Pakkanen 2022 decouple roughness from the large-scale
   behaviour).
2. **Day-to-day varying microstructure noise.** One-minute realized variance is dominated by
   noise on noisy days. Any noise correction applied at the one-minute level leaves an error
   shared by all blocks of the day. That holds for a pooled level, a rolling level or a per-day
   estimate: a per-day estimate from one day of one-minute returns has roughly 70% relative
   error. The shared error is far larger than the small-scale variation that identifies `H`,
   and `H` comes out 0.4–0.6 too high. With sparse sampling inside each block (2- to 6-minute
   returns averaged over offsets), the noise correction, and any error in it, is small.
   Time-varying noise levels are documented by Hansen & Lunde (2006) and Bandi & Russell (2008).
3. **The volatility proxy is noisy and integrated** (Cont & Das 2022; Fukasawa, Takabatake &
   Westphal 2022). Both effects matter most at the small scales where `H` lives.
4. **Microstructure noise, jumps, overnight returns and an intraday U-shape** contaminate the
   naive one-minute realized variance.
