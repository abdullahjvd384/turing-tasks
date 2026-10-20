# Run records (task 393445, 2026-10-20)

All runs on the author's laptop (4 cores, Windows 10 + WSL Ubuntu 24.04, Docker 29.9.1), verifier image
built from `tests/Dockerfile` (python:3.11-slim pinned by digest, numpy 1.26.4).

## Regeneration (verifier image)
`python3 /tests/generate_data.py /tmp/regen && diff -r /tmp/regen/tests/data /tests/data` -> no difference
(all 18 hidden CSV files and ground_truth.json); sha256(ground_truth.json) =
9bf3cff2f789cb09d51e5c80c5501a8f1a2d06bd180a9fa32e42090fa1c7385a. The spectral radius is stored rounded to
10 decimals (Windows and Linux LAPACK differed in the 16th digit before).

## Exit-path isolation (verifier image, `isolation_check.py`)
ok / crash / no_output / bad_json / timeout: no live runner process, no runner-owned file or IPC object after
any path; output used only on exit 0. ALL PASS.

## Reference on the shipped hidden sets (Windows venv, numpy 1.26.4)
| Set | max abs err A | err rho | max abs err f |
|---|---|---|---|
| hidden_1 | 0.067 | +0.031 | 0.074 |
| hidden_2 | 0.037 | +0.016 | 0.043 |
| hidden_3 | 0.043 | +0.005 | 0.047 |
| hidden_4 | 0.086 | +0.037 | 0.119 |
| hidden_5 | 0.054 | -0.015 | 0.046 |
| hidden_6 | 0.030 | -0.000 | 0.028 |
Tolerances 0.11 / 0.08 / 0.16.

## Real-verifier controls
See control_results.json (all 23 graded controls as expected; the smoother widths 2 and 6 min were not graded:
stopped for time; widths 1 and 1.5 min and the raw-stamp smoother were). Reference: reward 1, 27/27, 405 s for six sets (two control streams in
parallel). Comparator: reward 1, 569 s.

## Harbor
Harbor 0.24, local Docker: `harbor run -a oracle -k 1 -n 1` -> 1 trial, 0 exceptions, mean reward 1.000
(11 min 37 s including solve.sh, one control stream running in parallel); `harbor run -a nop` -> 1 trial,
0 exceptions, reward 0.0.
