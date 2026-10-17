# instruction.md — facts checklist (#392762, production-line-stop-cascades)

If the author rewrites the instruction, every fact below must stay, with these exact numbers.

## A. Data
- `/root/data/dataset_1..3`; micro-stops of the three stations of one production line over 20 shifts; no ground truth.
- `stops.csv` (`time` s since 00:00 of the first day, millisecond resolution, sorted; `station` 0–2), `shifts.csv`
  (`shift`, `start`, `end`), `outages.csv` (`start`, `end` of data-logger outages). One absolute example path per basename.

## B. Model
- Three-type linear Hawkes; kernel $ A[i][j] \, g_j(s) $; rows = station of the follow-on stop, columns = station of
  the causing stop; truncated power law on $ 0 \le s \le 600 $ s; $ 1 \le c_j \le 10 $ s, $ 0.4 \le \gamma_j \le 0.9 $.
- Zero intensity outside shifts; no stop causes another across the idle period between shifts.
- Fresh stops = shift profile (same every shift; may differ by station/dataset; no features shorter than about an
  hour; up to about a factor of two in the first or last hour) × ONE condition level shared by all stations: random
  within shifts, form unspecified, exogenous, independent across shifts, same statistics within a dataset; SD at most
  its mean; one-minute correlation at least 0.8. **Never** mention regimes, jumps, Markov, dwell or lognormal.
- Outages: stops keep happening and may cause later stops, but are not recorded.

## C. Output (the formulas must stay exact)
- JSON with exactly `cascade_size` and `load_reduction`, each 3 numbers in station-label order.
- $ m $ = mean fresh-stop rates (expected fresh stops per second of shift time, averaged over the shift).
- `cascade_size[j]` = $ \sum_i [(I - A)^{-1}]_{ij} - 1 $.
- `load_reduction[j]` = $ 1 - \mathbf{1}^\top (I - A_{(j)})^{-1} m / \mathbf{1}^\top (I - A)^{-1} m $, $ A_{(j)} $ = $ A $ with column $ j $ zeroed.

## D. Contract and scoring
- Six hidden datasets, between 15,000 and 37,000 recorded stops, at most 1.75× the largest development dataset (measured 15,382–36,415; 1.71×).
- Per run: 600 s, 2 CPUs, 4096 MB, 10240 MB disk; no network + the `AF_UNIX`/`AF_NETLINK`/`io_uring`/32-bit sentence;
  unprivileged; empty working dir and Numba cache; the reset sentence; exit status 0; read-only dirs; packages.
- Absolute errors: TOL_K per cascade size, TOL_R per load reduction (values from the calibration, equal to
  `tests/test_state.py`); all checks on all sets.
