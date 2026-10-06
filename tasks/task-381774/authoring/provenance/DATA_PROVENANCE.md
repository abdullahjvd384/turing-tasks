# Data provenance

All data in this task is **synthetic**, produced by `generate_data.py` in this folder with fixed
seeds. No external or licensed data is used. Regenerate everything with:

```
python3 authoring/provenance/generate_data.py <task_dir>
```

| Output | Contents | Visible to agent |
|---|---|---|
| `environment/data/dataset_{1,2,3}/prices.csv.gz` | development datasets | yes |
| `authoring/provenance/dev_truth.json` | ground truth of the development datasets | no (not in any image) |
| `tests/data/hidden_{1..6}/hidden_prices.csv.gz` | hidden grading datasets (the verifier hands each to the estimator as `prices.csv.gz`) | no (verifier image only, root-only permissions) |
| `tests/data/ground_truth.json` | ground truth of the hidden datasets | no (verifier image only, root-only permissions) |

Each dataset is 3780 trading days (15 years) × 391 one-minute prices (09:30–16:00), about 5 MB gzipped.
The gzip header carries `mtime=0`, so regeneration on the same platform is byte-identical.
Checked on 2026-10-06 by regenerating in the verifier image (Linux, numpy 1.26.4): 8 of the 9
datasets match the shipped files exactly. In hidden 4, 21 of 1,477,980 prices differ by one cent:
values that sit on a rounding tie after `exp()` round differently under the Windows and Linux
math libraries. This does not affect the ground truth (H is the generating parameter), and the
reference estimate on the two versions agrees to 10⁻⁶ (0.246881 vs 0.246880).

## Forward model

Time unit: one trading day. The volatility clock runs in trading time only (09:30–16:00); the
overnight period takes no time.

- **Log-volatility.** `X` is a stationary fractional Ornstein–Uhlenbeck process,
  `dX = −κ X dt + η dW^H`. The fBm increments are exact (Davies–Harte circulant embedding) on
  the one-minute grid, and the drift is applied by the exact AR(1) recursion
  `X_{k+1} = e^{−κ dt} X_k + η ΔW^H_k`. A burn-in of `min(4/κ, 3000)` days is discarded.
- **Spot volatility.** `σ(t) = σ0 · s(τ) · exp(X_t)`, with the intraday variance profile
  `s(τ)² = (1 + depth·x² + skew·x)/(1 + depth/3)`, `x = 2τ − 1`. This is a U- or J-shape with
  mean 1, identical every day.
- **Efficient price.** Within a day, one-minute log returns are `σ(t)·√dt·N(0,1)` plus
  compound-Poisson jumps (`Poisson(λ_J)` per day at uniform minutes, sizes `N(0, (c_J σ0)²)`).
  Between days the log price moves by `N(0, (c_night σ0)²)` (overnight return).
- **Observation.** `price = round(exp(log P + ε), 2)`, where `ε ~ iid N(0, ω²)` is
  microstructure noise and prices are rounded to the cent.

`η` is set from a target standard deviation `sd1` of the lag-1 change of the daily average of
`2X` (`η = sd1 / (2 √φ_H(1))`), so every dataset has a realistic day-to-day volatility of
volatility. The mean-reversion rate `κ` is chosen per dataset (timescales of 36 to 1000 trading
days) so that the stationary standard deviation of log-volatility `X` is 0.39–0.53 in every dataset,
the range seen in equity data. Rough volatility mean-reverts slowly; classical volatility within weeks.

## Ground truth

`hurst` is the generating `H`, known by construction. `eta` and `kappa` are stored for
information only and are not graded.

## Parameter sets

| Dataset | H | κ (1/day) | η | σ0 (daily) | ω (noise s.d.) | jumps/day | Design purpose |
|---|---|---|---|---|---|---|---|
| dev 1 | 0.12 | 0.003 | 0.294 | 1.1% | 1.5e-4 | 0.10 | rough, as in the empirical literature |
| dev 2 | 0.30 | 0.008 | 0.178 | 0.9% | 1.2e-4 | 0.15 | intermediate |
| dev 3 | 0.50 | 0.028 | 0.122 | 1.3% | 2.0e-4 | 0.05 | classical (Markov) volatility |
| hidden 1 | 0.05 | 0.001 | 0.425 | 1.0% | 1.5e-4 | 0.10 | very rough |
| hidden 2 | 0.09 | 0.002 | 0.352 | 1.2% | 1.8e-4 | 0.12 | rough (empirical value) |
| hidden 3 | 0.15 | 0.004 | 0.252 | 0.9% | 1.0e-4 | 0.20 | rough, frequent jumps |
| hidden 4 | 0.25 | 0.006 | 0.188 | 1.1% | 1.5e-4 | 0.08 | mildly rough. Here the opposing biases of the textbook estimator roughly cancel |
| hidden 5 | 0.40 | 0.015 | 0.143 | 1.0% | 1.3e-4 | 0.10 | nearly smooth, J-shaped intraday profile |
| hidden 6 | 0.50 | 0.028 | 0.122 | 1.2% | 1.7e-4 | 0.10 | classical smooth volatility, which the textbook method reports as rough |

## Deliberately injected difficulties

1. **The volatility proxy is noisy.** Daily realized variance has a sampling error of a few
   percent, plus the microstructure-noise bias. In logs this adds roughly white noise to the
   day-to-day series. That noise flattens the log-variogram at short lags and makes volatility
   look **rougher** than it is (Cont & Das 2022; Fukasawa, Takabatake & Westphal 2022).
2. **Daily integration smooths.** Integrated variance is an intraday-weighted average of spot
   variance, so its log-variogram is steeper at short lags than that of spot log-volatility. On
   its own this makes volatility look **smoother**. The two biases point in opposite
   directions, and their balance depends on H, so the textbook estimate is wrong by different
   amounts at different H.
3. **Mean reversion** bends the variogram at long lags.
4. **Microstructure noise, jumps, overnight returns** contaminate the naive one-minute
   realized variance.
