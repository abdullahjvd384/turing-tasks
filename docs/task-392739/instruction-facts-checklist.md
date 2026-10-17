# instruction.md — facts checklist (#392739, contact-centre-repeat-demand)

The instruction is #390027's final text with domain terms substituted (PROJECT_LOG §2). If the
author rewrites it, every fact below must stay, with these exact numbers.

## A. Data
- `/root/data/dataset_1..3`; one service centre's three contact channels over 20 operating days; no ground truth.
- `contacts.csv` (`time`: seconds since 00:00 of the first day, millisecond resolution, sorted; `channel` 0–2),
  `days.csv` (`day`, `open`, `close`), `outages.csv` (`start`, `end` of contact-log outages). One absolute example path per basename.

## B. Model
- Three-type linear Hawkes; kernel $ A[i][j] \, g_j(s) $, rows = channel of the repeat contact, columns = channel of the
  causing contact; $ g_j \propto (1 + s/c_j)^{-(1+\gamma_j)} $ on $ 0 \le s \le 600 $ s, zero beyond.
- $ 1 \le c_j \le 10 $ s, $ 0.4 \le \gamma_j \le 0.9 $ (identifiability).
- Zero intensity outside operating hours; no repeat contacts caused across the overnight closure.
- Fresh demand = daily profile (same every day; may differ by channel/dataset; no features shorter than about an
  hour; up to about a factor of two in the first or last hour) × ONE demand level shared by all three channels.
- Level: random within days, form unspecified, exogenous (not influenced by the contacts), independent across days,
  same statistics on every day of a dataset; SD at most its mean; one-minute correlation at least 0.8.
- **Never** mention regimes, surges as jumps, switching, Markov, dwell times or lognormal: that is the crux.
- Outages: contacts keep arriving and may cause later contacts, but are not recorded.

## C. Contract (keep word for word)
- `/root/estimator/estimate.py`; CLI; JSON with exactly `branching_matrix` (3×3 non-negative) and
  `endogenous_fraction` (3 values in [0, 1]: share of **that channel's** recorded contacts caused by an earlier contact).
- Six hidden datasets; about 17,000–36,000 recorded contacts, up to about 1.7× the largest development dataset.
- Per run: 600-second limit, 2 CPUs, 4096 MB, 10240 MB disk; no network + the `AF_UNIX` / `AF_NETLINK` / `io_uring` /
  32-bit sentence; unprivileged; empty working dir and Numba cache; the reset sentence; "A run counts only if the
  program exits with status 0"; read-only `/root/estimator/` and `--data-dir`; temp files in the working dir or `/tmp`.
- Packages: stdlib, numpy 1.26.4, scipy 1.13.1, pandas 2.2.2, numba 0.60.0.

## D. Scoring
- Absolute errors: 0.10 per matrix entry, 0.07 spectral radius, 0.10 per fraction; all checks on all sets.

## E. Closing line (exact)
`You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.`
