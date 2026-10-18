# Disclosed bounds on the shared line-condition level (all nine datasets)

Stated: standard deviation at most 1.6 times the mean (CV <= 1.6); correlation at least 0.8 one minute apart;
kernel ranges 3 <= c_j <= 30 s, 0.4 <= gamma_j <= 0.9. Generator: Markov jump level, CV = sqrt(exp(lev_sd^2) - 1),
correlation at lag u = exp(-u / dwell).

| dataset | lev_sd | dwell (s) | CV | corr 60 s | c range (s) | gamma range |
|---|---|---|---|---|---|---|
| dev 1 | 1.1 | 320 | 1.534 | 0.829 | 7.5-18 | 0.5-0.8 |
| dev 2 | 1.1 | 280 | 1.534 | 0.807 | 4.5-16.5 | 0.45-0.7 |
| dev 3 | 1.1 | 460 | 1.534 | 0.878 | 3-13.5 | 0.4-0.7 |
| hidden 1 | 1.1 | 300 | 1.534 | 0.819 | 6-21 | 0.5-0.85 |
| hidden 2 | 1.1 | 280 | 1.534 | 0.807 | 4.5-18 | 0.45-0.75 |
| hidden 3 | 1.1 | 400 | 1.534 | 0.861 | 6-15 | 0.5-0.7 |
| hidden 4 | 1.1 | 350 | 1.534 | 0.842 | 6-12 | 0.5-0.65 |
| hidden 5 | 1.1 | 510 | 1.534 | 0.889 | 4.5-15 | 0.45-0.75 |
| hidden 6 | 1.1 | 280 | 1.534 | 0.807 | 4.5-27 | 0.45-0.9 |

Margins: CV at most 1.534 (bound 1.6); one-minute correlation at least 0.807 (bound 0.8).
Shift profile: largest change within the first or last hour 1.89x (stated: up to about a factor of two).
