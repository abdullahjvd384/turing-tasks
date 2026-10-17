# Disclosed bounds on the shared demand level (all nine datasets)

The instruction leaves the form of the shared demand level unspecified but discloses two restrictions:
its standard deviation is at most its mean (coefficient of variation <= 1), and the correlation between
its values one minute apart is at least 0.8. In the generator the level is a Markov jump process (fresh
lognormal draw, mean 1, log-sd `lev_sd`, at the open and at Poisson switch times with mean spacing `dwell`),
so coefficient of variation = sqrt(exp(lev_sd^2) - 1) and correlation at lag u = exp(-u / dwell).

| dataset | lev_sd | dwell (s) | level CV (bound <= 1) | corr at 60 s (bound >= 0.8) | corr at 600 s | kernel c range (s) | kernel gamma range |
|---|---|---|---|---|---|---|---|
| dev 1 | 0.6 | 780 | 0.658 | 0.926 | 0.463 | 2.5-6 | 0.5-0.8 |
| dev 2 | 0.65 | 510 | 0.725 | 0.889 | 0.308 | 1.5-5.5 | 0.45-0.7 |
| dev 3 | 0.55 | 1020 | 0.594 | 0.943 | 0.555 | 1-4.5 | 0.4-0.7 |
| hidden 1 | 0.6 | 660 | 0.658 | 0.913 | 0.403 | 2-7 | 0.5-0.85 |
| hidden 2 | 0.7 | 450 | 0.795 | 0.875 | 0.264 | 1.5-6 | 0.45-0.75 |
| hidden 3 | 0.6 | 900 | 0.658 | 0.936 | 0.513 | 2-5 | 0.5-0.7 |
| hidden 4 | 0.55 | 780 | 0.594 | 0.926 | 0.463 | 2-4 | 0.5-0.65 |
| hidden 5 | 0.65 | 1140 | 0.725 | 0.949 | 0.591 | 1.5-5 | 0.45-0.75 |
| hidden 6 | 0.7 | 420 | 0.795 | 0.867 | 0.240 | 1.5-9 | 0.45-0.9 |

Margins: CV at most 0.795 against the bound 1; one-minute correlation at least 0.867 against the
bound 0.8. Both bounds hold for a jump process and for a smooth (log-Gaussian AR(1)) level alike, so they
do not reveal the form. Kernel parameters lie in the stated ranges 1 <= c_j <= 10 s, 0.4 <= gamma_j <= 0.9.
