# Disclosed bounds on the activity level and the kernel timescale (all nine datasets)

The instruction leaves the form of the shared activity level unspecified but discloses two
restrictions: its standard deviation is at most its mean (coefficient of variation ≤ 1), and the
correlation between its values one minute apart is at least 0.8. In the generator the level is a
Markov jump process (fresh lognormal draw, mean 1, log-sd `lev_sd`, at the open and at Poisson
switch times with mean spacing `dwell`), so

- coefficient of variation = sqrt(exp(lev_sd²) − 1);
- correlation at lag u = P(no switch in u) = exp(−u / dwell).

Kernel columns: share of the reaction-delay density within 60 s, and its median, over the three
triggering instruments (from the stated truncated power law with the generating `c_j`, `γ_j`).

| dataset | lev_sd | dwell (s) | level CV (bound ≤ 1) | corr at 60 s (bound ≥ 0.8) | corr at 600 s | kernel mass < 60 s | median delay (s) |
|---|---|---|---|---|---|---|---|
| dev 1 | 0.60 | 720 | 0.658 | 0.920 | 0.435 | 0.85–0.87 | 5.2–7.8 |
| dev 2 | 0.65 | 540 | 0.725 | 0.895 | 0.329 | 0.86–0.88 | 4.6–7.8 |
| dev 3 | 0.55 | 1080 | 0.594 | 0.946 | 0.574 | 0.85–0.90 | 3.7–7.7 |
| hidden 1 | 0.60 | 600 | 0.658 | 0.905 | 0.368 | 0.87–0.88 | 5.2–8.4 |
| hidden 2 | 0.70 | 480 | 0.795 | 0.882 | 0.287 | 0.86–0.89 | 4.5–8.5 |
| hidden 3 | 0.60 | 960 | 0.658 | 0.939 | 0.535 | 0.86–0.88 | 5.2–7.8 |
| hidden 4 | 0.55 | 720 | 0.594 | 0.920 | 0.435 | 0.87–0.88 | 5.2–7.0 |
| hidden 5 | 0.65 | 1200 | 0.725 | 0.951 | 0.607 | 0.87–0.88 | 4.6–7.2 |
| hidden 6 | 0.70 | 420 | 0.795 | 0.867 | 0.240 | 0.86–0.87 | 4.6–10.0 |

Margins: CV at most 0.795 against the bound 1 (≥ 0.205); one-minute correlation at least 0.867
against the bound 0.8 (≥ 0.067). Both bounds hold for a jump process and for a smooth
(log-Gaussian AR(1) / Ornstein–Uhlenbeck) level alike, so they do not reveal the form.
