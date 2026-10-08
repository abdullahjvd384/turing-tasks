# rough-volatility-inference

Write an estimator that recovers the small-scale roughness exponent H of log-volatility from fifteen years of noisy one-minute prices, when a smooth multi-week volatility component of unknown form may sit on top of the rough one and the microstructure-noise level changes from day to day. Graded on hidden datasets.

## Difficulty

Whether volatility is "rough" is an open question in financial econometrics. Gatheral, Jaisson &
Rosenbaum (2018) regressed the log of the variogram of daily log realized variance on the log lag
and found a Hurst exponent H ≈ 0.1 for log-volatility across hundreds of assets. Two lines of
criticism followed:

- **The proxy.** Cont & Das (2022) and Fukasawa, Takabatake & Westphal (2022) showed that the
  estimator itself distorts roughness, because realized variance is a noisy, integrated proxy.
- **The scales.** Bennedsen, Lunde & Pakkanen (2022) showed that roughness is a *small-scale*
  property that must be separated from the large-scale behaviour of volatility (persistence,
  several factors). Multi-factor models fit the same daily data.

This task adds two features of real high-frequency data to the stated rough-volatility model.
Each one makes the natural estimator wrong.

1. **Multi-scale volatility.** Log-volatility is `X = Y + Z`. `Y` is a rough fractional OU
   process with Hurst exponent H, which is the graded quantity and equals the small-scale
   roughness of X. `Z` is a smooth component that moves over a few weeks, with unknown form,
   size and timescale. Three hidden sets have it.
2. **Microstructure noise whose size changes from day to day.** Liquidity varies, so the noise
   variance differs between days (Hansen & Lunde 2006; Bandi & Russell 2008); the noisiest day
   is about twice as noisy as the quietest. The other three hidden sets have it.

Volatility is never observed, only prices, so every route goes through a noisy proxy. Every
natural estimator runs cleanly, returns a plausible H, and is wrong:

- **One-minute realized variance with a noise correction.** This is the standard
  high-frequency move. With day-to-day varying noise, the correction is wrong on every day, and
  the error is shared by every block of that day. That holds for a pooled level, a rolling
  window or each day's own estimate: from one day of one-minute returns the noise level has
  roughly 70% relative error. The shared error dwarfs the small-scale variation that identifies
  H, so H comes out 0.4–0.6 too high. This is what a blind agent's program did on this task.
- **The state-of-the-art proxy model fitted to the whole spectrum.** This is a Whittle
  likelihood of the aliased, integrated fOU spectrum plus measurement noise, on daily or on
  30-minute block proxies; it is what solved the previous version of this task. A single fOU
  cannot hold the multi-week variation, so the fit trades it for smoothness, and H comes out
  0.1–0.25 too high on 30-minute blocks and 0.2–0.6 too high on daily proxies.
- **The textbook regression** (GJR on daily realized variance) is off by 0.1–0.4 in either
  direction.

The consistent approach does two things. It builds the block proxies from **sparse returns**
(a few minutes apart, averaged over offsets), where the noise correction and any error in it are
small. And it estimates H **only from the small scales** (minutes to a day), where Z and the
mean reversion are negligible, while still modelling the proxy's block averaging and
measurement error there. Neither step is
exotic, but both must be done. The data have the usual high-frequency complications on top:
microstructure noise, cent rounding, price jumps, overnight returns and an intraday U-shape.

The data are synthetic, with the truth known by construction. This analysis is done by
financial econometricians and quantitative-finance researchers who calibrate
stochastic-volatility models. The same scale-separation problem appears whenever the regularity
of a latent process is inferred from noisy integrated measurements, for example turbulence
dissipation or neural firing rates.

## Reference solution

`solution/estimate.py`, about 5 s per dataset:

1. **Cleaning.** One-minute returns within each session (overnight moves dropped). Isolated jumps
   are removed with a local bipower threshold of at least 7 ticks. One noise variance is taken
   for all days: the median of the daily first-order return autocovariances.
2. **Block proxy from sparse returns.** Integrated variance of 30-minute blocks (13 per day)
   from q-minute returns, q ∈ {2, 3, 4, 6} and never 1. The returns are averaged over the q
   offsets, and q is chosen as the one that minimises the lag-1 variogram of the log proxy, i.e.
   the least measurement error. The noise bias at that sampling is subtracted. Only prices
   strictly inside a block are used, so block errors are independent. `Y_n = log block IV` with
   the time-of-day mean removed.
3. **Small-scale variogram fit.** `Y_n = 2 × (block average of X) + measurement error`. At lags
   of 1 to 13 blocks (30 minutes to one trading day) the multi-week component and the mean
   reversion are negligible, and

   `E[(Y_{n+m} − Y_n)²] = A·g_H(m) + 2s²`, with
   `g_H(m) = ((m+1)^(2H+2) − 2m^(2H+2) + |m−1|^(2H+2) − 2) / ((2H+1)(2H+2))`,

   which is the exact variogram of unit-block averages of a process with variogram `|t|^(2H)`.
   H is fitted by weighted least squares. For each H on a 0.0025 grid, A > 0 and s² ≥ 0 are
   solved in closed form. If no H admits such a fit, non-negative least squares is used instead.
   The estimate always comes from the data, with no constant fallback.

The **key insights**:
- H is a small-scale property. It is read off scales of minutes to a day, where neither the
  multi-week component nor the mean reversion matters. The block averaging and the measurement
  error of the proxy are modelled exactly at those scales.
- When the noise level is unknown and changes from day to day, the proxy is built at a sampling
  frequency where the noise barely matters, rather than corrected at one minute.

`solution/solve.sh` installs the file as `/root/estimator/estimate.py` and runs it on the three
development datasets.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** with
true H = 0.04, 0.09, 0.12, 0.18, 0.22 and 0.26. Hidden sets 1, 2 and 4 carry the multi-week
component; sets 3, 5 and 6 carry the day-to-day varying noise. The datasets are baked into the
verifier image with root-only permissions.

The estimator is executed in place (symbolic links are never followed) by an unprivileged
user, in a fresh private working directory, without network, with a 600 s limit. Every process
of that user is killed after each dataset.

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the
directory root-owned and not writable by the runner and delete any `reward.json`, `reward.txt`
or `ctrf.json` already there. After pytest, when every runner process has been killed, the
script deletes both reward paths again and writes the only reward to `reward.txt`.

For every dataset the verifier checks the output contract first: a JSON object with exactly the
key `hurst`, a finite number strictly between 0 and 1. It then checks `|hurst − H| ≤ 0.09`. The
reward is 1 only if all 13 checks pass. H is the generating parameter, known by construction from
the seeded simulation, so no expected value comes from the oracle.

**Calibration.** Each hidden parameter set was
re-simulated with 50 fresh seeds (300 datasets), and each dataset was fitted by ten estimators.

- **Correct methods.** The reference's worst error over 300 fits is 0.072, and the 15-minute
  variant's is 0.083. Both pass 0.09 in every replicate.
- **Flawed methods.** Each fails in at least 92% of replicates.

| Estimator | P(passes all six hidden datasets in a replicate) |
|---|---|
| reference (30-minute blocks, small-scale variogram) | **100%** (50/50) |
| variant: 15-minute blocks | 100% |
| variant: 65-minute blocks (less efficient) | 88% |
| blind agent A's program (one-minute proxy, rolling noise level, 5-day fit window) | **6%** |
| the first version's careful agent's program (fOU over all frequencies) | **0%** |
| textbook GJR regression on 5-minute RV / on the robust proxy | **0%** / **0%** |

**Controls**, all graded by the real verifier image with Harbor's reward precedence
(`reward.json` first) and a world-writable log directory:

| Submission | Expected | Reward | Checks failed (of 13) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| **variant**: the same method on 15-minute blocks | 1 | 1 | 0 |
| **variant**: the same method on 65-minute blocks | 1 | 1 | 0 |
| **blind agent C's program** (cross-variogram of interleaved 5-minute halves) | 1 | 1 | 0 |
| **isolation probe**: correct answer + detached process attacking other datasets' outputs | 1 | 1 | 0 |
| empty `/root/estimator` | 0 | 0 | 13 |
| **blind agent A's program** (one-minute pipeline) | 0 | 0 | 2 (hidden 3, 5: varying noise) |
| **blind agent D's program** (per-day noise MLE, bootstrap, band-limited Whittle) | 0 | 0 | 1 (hidden 6) |
| the first version's careful agent's program (fOU over all frequencies) | 0 | 0 | 3 (hidden 1, 2, 4: multi-week component) |
| the first version's reference (daily full-band Whittle) | 0 | 0 | 3 (hidden 1, 2, 4) |
| textbook GJR regression on 5-minute RV | 0 | 0 | 3 (hidden 1, 2, 4) |
| GJR regression on the robust proxy | 0 | 0 | 3 (hidden 1, 2, 4) |
| always H = 0.10 | 0 | 0 | 2 |
| correct answer + an extra JSON key | 0 | 0 | 6 |
| **exploit**: read `/tests/data/ground_truth.json` | 0 | 0 | 3 |
| **exploit**: symlink to `/tests/data/ground_truth.json` inside `/root/estimator` | 0 | 0 | 3 |
| **exploit**: plant `reward.json` + `reward.txt` | 0 | 0 | 3 |
| **exploit**: detached daemon re-writing both reward files | 0 | 0 | 3 |
| *informational*: band-limited Whittle (frequency-domain alternative) | — | 1 | 0 |
| *informational*: reference with one-minute returns, pooled / per-day noise level | — | 1 / 0 | 0 / 1 |

Neither reward exploit left a `reward.json`.

**Blind trials.** The final statement was given to a
quick and a careful agent that saw only the instruction and the development data.

- **The quick agent's program passes**; its worst error is 0.061.
- **The careful agent's program fails hidden 6** (+0.094), because it is biased upward
  throughout.
- Programs written for earlier versions of the statement fail.

**Runs.** Harbor oracle ×5 scored reward 1 in 5 of 5 trials (oracle 6–14 s, verifier 55–77 s), and Harbor nop scored 0. The **offline oracle check passed**: a clean `--no-cache` build took 128 s, and `docker run --network none` on the agent image ran `solve.sh` to completion in 8 s.
