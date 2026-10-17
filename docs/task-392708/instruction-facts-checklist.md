# instruction.md — facts checklist (#392708, spike-train-coupling-inference)

The instruction is the author's #381730 text with domain terms and units substituted (see
PROJECT_LOG §3). If the author rewrites it, every fact below must stay, with these exact numbers.

## A. Data
- `/root/data/dataset_1`, `/root/data/dataset_2`, `/root/data/dataset_3`; three channels, 20 trials; no ground truth.
- `spikes.csv` (`time` in ms from the start of the recording, microsecond resolution, sorted; `channel` 0–2),
  `trials.csv` (`trial`, `start`, `end`), `artifacts.csv` (`start`, `end`). One absolute example path per basename.

## B. Model
- Three-type linear Hawkes; kernel $ A[i][j] \, g_j(s) $, $ s $ in ms; $ g_j \propto (1 + s/c_j)^{-(1+\gamma_j)} $ on
  $ 0 \le s \le 600 $ ms, zero beyond; rows evoked, columns triggering.
- $ 1 \le c_j \le 10 $ ms, $ 0.4 \le \gamma_j \le 0.9 $ (identifiability: excludes slow kernels).
- Intensity zero outside trials; no evoked spikes across the inter-trial interval.
- Background = stimulus-locked profile (same every trial, may differ by channel/dataset; no features shorter
  than about 3.6 s; up to about a factor of 2 within the first or last 3.6 s) × excitability level.
- Level: random within trials, form unspecified, exogenous (not influenced by the spikes), independent across
  channels and trials, same statistics within a dataset; $ \operatorname{corr}(\text{level}_i(t), \text{level}_i(t+u)) \ge 1 - u/420 $, $ u \ge 0 $ ms.
- **Never** mention states, regimes, jumps, Markov, up/down, dwell times or lognormal: that is the crux.
- Artifact windows: spikes still occur and evoke spikes, but are not recorded.

## C. Contract (keep word for word: the auto reviewer checks these against the tests)
- `/root/estimator/estimate.py`, CLI `--data-dir <DIR> --output <FILE>`, JSON with exactly `branching_matrix`
  (3×3 non-negative) and `endogenous_fraction` (3 values in [0, 1], share of **that channel's** recorded spikes).
- Six hidden datasets, same format and trial times; 17,500–34,500 recorded spikes, up to 1.5× the largest dev set.
- No network + the sentence on `AF_UNIX` / `AF_NETLINK` / `io_uring` / 32-bit system calls.
- Packages: stdlib, numpy 1.26.4, scipy 1.13.1, pandas 2.2.2, numba 0.60.0.
- Per run: 600-second limit, 2 CPUs, 4 GB, 10240 MB disk; empty working dir and Numba cache; the reset sentence
  (processes stopped, every file deleted incl. `/tmp`); "A run counts only if the program exits with status 0";
  read-only `/root/estimator/` and `--data-dir`; temp files in the working dir (= `$HOME`) or `/tmp`.

## D. Scoring
- Absolute errors: 0.10 per matrix entry, 0.07 spectral radius, 0.10 per fraction; all checks on all sets.

## E. Closing line (exact)
`You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.`
