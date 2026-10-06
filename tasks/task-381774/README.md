# rough-volatility-inference

Write an estimator that recovers the Hurst exponent of log-volatility from fifteen years of noisy one-minute prices, graded on hidden datasets that range from rough to classical smooth volatility.

## Difficulty

Whether volatility is "rough" is an open question in financial econometrics. Gatheral, Jaisson &
Rosenbaum (2018) regressed the log of the variogram of daily log realized variance on the log lag
and found a Hurst exponent H ≈ 0.1 for log-volatility across hundreds of assets. A large rough
volatility literature followed. Cont & Das (2022) and Fukasawa, Takabatake & Westphal (2022) then
showed that the estimator itself manufactures roughness. The question is still debated.

The difficulty is that volatility is never observed. The analyst sees only prices, and every
daily volatility proxy differs from the spot volatility that H describes in two ways. Each one
biases the textbook estimate in the opposite direction:

1. **Measurement error.** Realized variance is computed from a finite number of noisy returns.
   In logs this adds roughly white noise to the day-to-day series. That inflates the variogram at
   short lags and makes volatility look **rougher** than it is.
2. **Integration.** Integrated variance is an average of spot variance over the day, weighted by
   the intraday activity profile. Averaging smooths the series and makes volatility look
   **smoother**.

How the two balance depends on H, so the textbook regression is wrong by a different amount on
every dataset:

- **Rough data (H = 0.05).** It reads 0.13.
- **H ≈ 0.25.** The two biases happen to cancel, and it looks right.
- **Classical smooth volatility (H = 0.5).** It reports about 0.32, so it calls a classical
  diffusive model rough. That is exactly the artefact at the centre of the debate.

Fixing only one effect is not enough:

- A noise-robust proxy fed into the same regression overshoots on rough data by +0.11 to +0.14.
- A model with measurement noise but no daily integration overshoots by up to +0.2.
- A model with integration but no noise term undershoots smooth data by −0.12 to −0.17.

On top of this, the data have the usual high-frequency complications: microstructure noise,
price jumps, overnight returns, an intraday U-shape and mean reversion. Each one contaminates a
naive one-minute realized variance.

Every one of these mistakes runs cleanly and returns a plausible H. The data are synthetic, with
the truth known by construction. This analysis is done by financial econometricians and
quantitative-finance researchers who calibrate stochastic-volatility models. The same
proxy-versus-latent problem appears whenever the roughness of an unobserved process is inferred
from noisy integrated measurements, for example turbulence dissipation or neural firing rates.

## Reference solution

`solution/estimate.py` has two stages.

1. **Daily proxy.** It computes one-minute realized variance within each session. Overnight
   returns are excluded. Jumps are truncated at 4.5× the local scale, where the local scale comes
   from the day's bipower variation and the intraday variance profile. It then subtracts the
   microstructure-noise bias 2nω̂², with ω̂² taken from the pooled first-order autocovariance of
   returns. It also estimates the intraday weights of spot variance in the daily integral.
2. **Whittle likelihood** for y_d = log proxy_d, using the exact spectral density of the model:

   f(λ) = 4 Σ_k S_X(λ + 2πk) |ŵ(λ + 2πk)|² + s²/2π

   - S_X(ω) = η² C_H |ω|^(1−2H) / (ω² + κ²) is the stationary fractional OU spectrum.
   - ŵ is the Fourier transform of the intraday weights, which turns spot into integrated
     variance.
   - The aliasing sum runs over |k| ≤ 60.
   - s² is the variance of the proxy's measurement error.

   H, η, κ and s² are fitted jointly by L-BFGS-B from three starting values of H. The answer is
   H.

The key insight is to model the proxy rather than the volatility. Daily log realized variance is
an integral of the latent process plus white measurement noise. Both pieces go into the
likelihood, so neither bias needs a hand-tuned correction. The approach follows Fukasawa,
Takabatake & Westphal (2022). Each dataset takes about 10 s.

`solution/solve.sh` installs the file as `/root/estimator/estimate.py` and runs it on the three
development datasets.

## Verification

TBD after calibration.
