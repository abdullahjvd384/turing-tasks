"""Text plots of the synthetic data and the reference's estimates against the truth (README "Synthetic data").

1. Development dataset 1 is re-simulated with its true labels (tests/generate_data.py is deterministic: the
   record is byte-identical to environment/data/dataset_1). For every trade, the lag to the trade before it
   (any instrument) is binned on a log scale; the bars split the later trade's true role: leg of a burst,
   primary trade of a fast-evoked decision (a hedge), anything else. Legs and hedges share the lags 0.02-0.5 s.
2. The reference's estimates on the six hidden files against the truth (worst entry of A, the spectral radius,
   the worst fraction, the fast shares).

usage: python synthetic_plots.py <task_dir> <reference outputs dir: ref_hidden_<k>_k0.json> OUT.txt
(shipped run: evidence/oracle_outputs = the outputs in determinism/run_1/diagnostics.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

TASK, REF, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

L = []
spec = G.SPECS["dev/dataset_1"]
T, I, K = G.simulate(spec, np.random.default_rng(spec["seed"]))
shipped = (TASK / "environment" / "data" / "dataset_1" / "trades.csv").read_text().splitlines()[1:]
same = len(shipped) == len(T) and all(r == f"{t:.3f},{i}" for r, t, i in zip(shipped, T, I))
lag = np.diff(T)
role = K[1:]
edges = np.array([0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0, 1e9])
labels = ["<10ms", "10-20ms", "20-50ms", "50-100ms", "0.1-0.2s", "0.2-0.5s", "0.5-1s", "1-2s", "2-5s", "5-20s",
          "20-100s", ">100s"]
L.append(f"== development dataset 1 (re-simulated with labels; identical to the shipped file: {same}), {len(T)} trades")
L.append("lag to the previous trade: L = leg of a burst, H = primary trade of a fast-evoked decision (hedge),")
L.append(". = any other trade; one character per 100 trades")
for a, b, lab in zip(edges[:-1], edges[1:], labels):
    sel = (lag >= a) & (lag < b)
    nl = int(np.isin(role[sel], (1, 3, 5)).sum()); nh = int((role[sel] == 4).sum()); no = int(sel.sum()) - nl - nh
    bar = "L" * round(nl / 100) + "H" * round(nh / 100) + "." * round(no / 100)
    L.append(f"{lab:>9s} | {bar:<60s} legs {nl:5d}  hedges {nh:5d}  other {no:5d}")
L.append("")
L.append("== reference (solution/estimate.py) on the six hidden files against the truth (verifier run 1, real verifier image)")
L.append("set      | trades | max|dA| | radius est / true | max|df| | fast share est        | fast share true")
truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
for k in range(1, 7):
    ds = f"hidden_{k}"
    p = REF / f"ref_{ds}_k0.json"
    if not p.exists():
        L.append(f"{ds}: no reference output"); continue
    r = json.loads(p.read_text()); t = truth[ds]
    A = np.asarray(r["branching_matrix"]); rho = float(max(abs(np.linalg.eigvals(A))))
    n = sum(1 for _ in open(TASK / "tests" / "data" / ds / "hidden_trades.csv")) - 1
    L.append(f"{ds} | {n:6d} | {np.abs(A - t['branching_matrix']).max():.3f}   | {rho:.3f} / {t['spectral_radius']:.3f}     "
             f"| {np.abs(np.subtract(r['endogenous_fraction'], t['endogenous_fraction'])).max():.3f}   "
             f"| {' '.join(f'{x:.3f}' for x in r['fast_share'])}   | {' '.join(f'{x:.3f}' for x in t['fast_share'])}")
OUT.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("\n".join(L))
