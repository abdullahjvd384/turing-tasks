# Disclosed bounds on the shared line-condition level (all nine datasets)

Stated: standard deviation at most the mean (CV <= 1); correlation at least 0.8 one minute apart; kernel
ranges 1 <= c_j <= 10 s, 0.4 <= gamma_j <= 0.9. Generator: Markov jump level, CV = sqrt(exp(lev_sd^2) - 1),
correlation at lag u = exp(-u / dwell).

| dataset | lev_sd | dwell (s) | CV | corr 60 s | c range (s) | gamma range |
|---|---|---|---|---|---|---|
| dev 1 | 0.6 | 720 | 0.658 | 0.920 | 2.5-6 | 0.5-0.8 |
| dev 2 | 0.65 | 540 | 0.725 | 0.895 | 1.5-5.5 | 0.45-0.7 |
| dev 3 | 0.55 | 1020 | 0.594 | 0.943 | 1-4.5 | 0.4-0.7 |
| hidden 1 | 0.6 | 660 | 0.658 | 0.913 | 2-7 | 0.5-0.85 |
| hidden 2 | 0.7 | 450 | 0.795 | 0.875 | 1.5-6 | 0.45-0.75 |
| hidden 3 | 0.6 | 900 | 0.658 | 0.936 | 2-5 | 0.5-0.7 |
| hidden 4 | 0.55 | 780 | 0.594 | 0.926 | 2-4 | 0.5-0.65 |
| hidden 5 | 0.65 | 1140 | 0.725 | 0.949 | 1.5-5 | 0.45-0.75 |
| hidden 6 | 0.7 | 420 | 0.795 | 0.867 | 1.5-9 | 0.45-0.9 |

Margins: CV at most 0.795 (bound 1); one-minute correlation at least 0.867 (bound 0.8).
Shift profile: largest change within the first or last hour 1.89x (stated: up to about a factor of two).
