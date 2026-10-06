# Contested conventions: enumeration and resolution

These are the points where competent practitioners could reasonably choose differently. Each
one that would change the verdict **must be stated in instruction.md**; the right-hand column
says what is stated. (Data Quality §11 and §12.)

| # | Convention | Alternatives | Changes verdict? | Resolution stated in instruction.md |
|---|---|---|---|---|
| 1 | What "H" refers to | Hurst exponent of the fBm driving log-volatility vs a regression slope, the roughness of the price, or the long-memory parameter d = H − 1/2 | **yes** | `sigma_t = c * s(tau) * exp(X_t)` with X a stationary fOU driven by fBm with Hurst exponent H; `hurst` = that H |
| 2 | Volatility of what | diffusive (continuous) part vs total variation including jumps | **yes** (jumps are not volatility) | the efficient price has a continuous part with spot volatility `sigma_t` plus occasional jumps |
| 3 | Clock | calendar time vs trading time | yes (overnight decorrelation) | volatility evolves in trading time only; the overnight period takes no time |
| 4 | Overnight returns | part of the day's variance vs not | yes | overnight price moves exist and are not part of the volatility |
| 5 | Intraday seasonality | part of X vs a separate deterministic factor | **yes** (otherwise H is not defined by X alone) | deterministic intraday pattern `s`, identical every day, multiplies `exp(X)` |
| 6 | Stationarity | fBm (non-stationary) vs stationary fOU | yes (long-lag behaviour) | stationary fOU with unknown `kappa > 0` |
| 7 | Observation noise | prices observed exactly vs with noise | no for the definition of H, but stated for completeness | observed price = efficient price with small independent noise, rounded to the cent |
| 8 | Time units | days vs years vs seconds | no (H is scale-free) | days, stated for completeness |
| 9 | Output range | H in (0, 1/2) vs (0, 1) | no (only the domain of the answer) | H lies strictly between 0 and 1 |

Withheld on purpose (normal for TB-Science): the tolerance value, the hidden H values, the noise
level, the jump rate, the shape of the intraday pattern, and every hint about method (no
"realized variance", "variogram", "Whittle", "measurement error", "integration").
