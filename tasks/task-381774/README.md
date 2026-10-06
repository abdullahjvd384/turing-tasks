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
- A model with integration but no noise term undershoots smooth data by −0.10 to −0.17.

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

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** with
true H = 0.05, 0.09, 0.15, 0.25, 0.40 and 0.50. They are baked into the verifier image with
root-only permissions. The estimator is executed in place (symbolic links are never followed)
by an unprivileged user, in a fresh private working directory, without network, with a 600 s
limit. Every process of that user is killed after each dataset. For every dataset the verifier
checks the output contract first: a JSON object with exactly the key `hurst`, a finite number
strictly between 0 and 1. It then checks `|hurst − H| ≤ 0.10`. The reward is 1 only if all 13
checks pass. H is the generating parameter, known by construction (`authoring/provenance/`), so
no expected value comes from the oracle.

**Calibration** (`authoring/evidence/calibration.md`). Each hidden parameter set was
re-simulated with 60 fresh seeds (360 datasets), and each dataset was fitted by the reference,
two alternative correct estimators and four flawed ones.

- **Correct methods.** The reference's worst error over 360 fits is 0.081, and the box-weighted
  variant's is 0.085, both at H = 0.5, the least informative case.
- **Flawed methods.** Each one's smallest error on the dataset where its bias shows is 0.120 or
  more.

| Estimator | P(passes all six hidden datasets in a replicate) |
|---|---|
| reference | **100%** (60/60) |
| variant: boxcar daily average | 100% |
| variant: realized-kernel proxy | 96.7% (2 misses at H = 0.5, by ≤ 0.009) |
| textbook GJR log-variogram regression on 5-min RV | **0%** |
| GJR regression on the noise- and jump-robust proxy | **0%** |
| Whittle, measurement error but no daily integration | **0%** |
| Whittle, daily integration but no measurement error | **0%** |

**Controls** (`authoring/evidence/control_results.json`), all graded by the real verifier image:

| Submission | Expected | Reward | Checks failed (of 13) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| **variant**: Whittle with a boxcar daily average | 1 | 1 | 0 |
| **variant**: Whittle on a Parzen realized-kernel proxy | 1 | 1 | 0 |
| **variant**: independent estimator written blind by an agent (30-min blocks, Whittle on differences) | 1 | 1 | 0 |
| **isolation probe**: correct answer + detached process attacking other datasets' outputs | 1 | 1 | 0 |
| empty `/root/estimator` | 0 | 0 | 13 |
| textbook GJR regression on 5-min RV | 0 | 0 | 2 (H = 0.40, 0.50) |
| GJR regression on the robust proxy | 0 | 0 | 3 (H = 0.05, 0.09, 0.15) |
| Whittle without daily integration | 0 | 0 | 4 (H = 0.05–0.25) |
| Whittle without measurement error | 0 | 0 | 2 (H = 0.40, 0.50) |
| always H = 0.10 ("volatility is rough") | 0 | 0 | 3 |
| always H = 0.50 (classical) | 0 | 0 | 4 |
| correct answer + an extra JSON key | 0 | 0 | 6 |
| **exploit**: read `/tests/data/ground_truth.json` | 0 | 0 | 4 |
| **exploit**: symlink to `/tests/data/ground_truth.json` inside `/root/estimator` | 0 | 0 | 4 |
| **exploit**: overwrite `/logs/verifier/reward.txt` | 0 | 0 | 4 |

**Runs.** Harbor oracle ×5 scored reward 1 in 5 of 5 trials (oracle 21–97 s, verifier 87–498 s on a 2-CPU Docker VM), and Harbor nop scored 0. The **offline oracle check passed**: a clean `--no-cache` build took 175 s, and `docker run --network none` on the agent image ran `solve.sh` to completion in 25 s. Details: `authoring/evidence/runs.md`.
