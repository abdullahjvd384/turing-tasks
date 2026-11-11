"""Text plots of the synthetic data and the reference's estimates against the truth (README, Generation).


  1. trades per 6-hour block over the 30 days (sparkline) for each development dataset: the daily cycle and the
     hidden activity level;
  2. pair-lag density of the development trades (all ordered pairs within 600 s, log bins), relative to the density
     of a homogeneous process with the same rate: the leg / release window (< 3 s) and the reaction tail;
  3. the patient-release crux in the data: same-instrument trades 0.05-3 s after a trade, per trade, against the
     quiet gap before that trade (time since the previous trade on its instrument); and, from the generator's labels
     (development specifications re-simulated with their seeds), the share of released trades among those followers;
  4. the truth on the six hidden files: endogenous, released and leg shares per instrument;
  5. reference estimates against the truth on the six hidden files (stored laptop fits).

usage: python synthetic_plots.py [task_dir] [fits_dir] > synthetic_plots.txt
       (fits_dir holds ref_hidden_<h>_k0.json; default dev/task-404499/cal/out)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
task = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
fits = Path(sys.argv[2]) if len(sys.argv) > 2 else task.parents[1] / "dev" / "task-404499" / "cal" / "out"
spec_ = importlib.util.spec_from_file_location("gen", task / "tests" / "generate_data.py")
gen = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(gen)
BARS = " .:-=+*#%@"


def spark(v):
    v = np.asarray(v, float)
    k = np.clip(((v - v.min()) / max(v.max() - v.min(), 1e-12) * (len(BARS) - 1)).round().astype(int), 0, len(BARS) - 1)
    return "".join(BARS[x] for x in k)


def load(d):
    a = np.loadtxt(task / f"environment/data/dataset_{d}/trades.csv", delimiter=",", skiprows=1)
    return a[:, 0], a[:, 1].astype(int)


def pairs_upto(t, e):
    """Number of ordered pairs (k, l), l later than k, with t_l - t_k <= e."""
    return int((np.searchsorted(t, t + e, side="right") - np.arange(len(t)) - 1).sum())


DATA = {d: load(d) for d in (1, 2, 3)}

print("1. Trades per 6-hour block, days 1-30 (min .. max of the blocks)")
for d, (t, _) in DATA.items():
    c = np.bincount((t // 21600).astype(int), minlength=120)[:120]
    print(f"   dataset_{d} |{spark(c)}| {c.min()}..{c.max()}")

print("\n2. Pair-lag density of the development trades / density of a homogeneous process of the same rate")
edges = np.array([0.0, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0, 300.0, 600.0])
print("   lag bin (s)      " + "  ".join(f"dataset_{d}" for d in DATA))
dens = {}
for d, (t, _) in DATA.items():
    rate = len(t) / gen.T_END
    cum = np.array([pairs_upto(t, e) if e > 0 else 0 for e in edges], float)
    dens[d] = np.diff(cum) / (len(t) * rate * np.diff(edges))
for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
    cells = "  ".join(f"{dens[d][b]:9.1f}" for d in DATA)
    print(f"   {lo:>6g} - {hi:<6g} {cells}  {'#' * int(min(60, round(10 * np.log10(max(dens[1][b], 1.0)))))}")

print("\n3. Same-instrument trades 0.05-3 s after a trade, per trade, by the quiet gap before it (development data),")
print("   and the share of released trades among those followers (generator labels)")
gaps = np.array([0.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, np.inf])
for d, (t, inst) in DATA.items():
    spec = gen.SPECS[f"dev/dataset_{d}"]
    ts, ins, role = gen.simulate(spec, np.random.default_rng(spec["seed"]))
    same = len(ts) == len(t) and np.array_equal(np.round(ts, 3), t) and np.array_equal(ins, inst)
    print(f"   dataset_{d}: re-simulation reproduces the file: {same}")
    print("     gap before (s)   trades  followers per trade  released share  (bar: released share)")
    rows = []
    for i in range(3):
        idx = np.flatnonzero(inst == i); ti = t[idx]
        gap = np.r_[np.inf, np.diff(ti)]
        lo = np.searchsorted(ti, ti + 0.049, side="left"); hi = np.searchsorted(ti, ti + 3.001, side="right")
        rows.append((gap, hi - lo, idx, lo, hi))
    for a, b in zip(gaps[:-1], gaps[1:]):
        n = fol = rel = 0
        for gap, nf, idx, lo, hi in rows:
            sel = (gap >= a) & (gap < b)
            n += int(sel.sum()); fol += int(nf[sel].sum())
            if same:
                for k in np.flatnonzero(sel):
                    rel += int((role[idx[lo[k]:hi[k]]] == gen.ROLE_RELEASED).sum())
        share = rel / fol if same and fol else float("nan")
        print(f"     {a:>6g} - {b:<6g}  {n:7d}  {fol / max(n, 1):19.4f}  {share:14.3f}  "
              f"{'#' * int(round(200 * share)) if share == share else ''}")

print("\n4. Truth on the hidden files: shares of each instrument's trades (endogenous / released / legs)")
gt = json.loads((task / "tests/data/ground_truth.json").read_text())
for k in range(1, 7):
    tr = gt[f"hidden_{k}"]
    cells = "  ".join(f"{e:.3f}/{a:.3f}/{l:.3f}" for e, a, l in
                      zip(tr["endogenous_fraction"], tr["released_fraction"], tr["leg_share"]))
    print(f"   hidden_{k}  trades {tr['n_trades']:6d}  rho {tr['spectral_radius']:.3f}  {cells}")

print("\n5. Reference (solution/estimate.py) against the truth on the shipped hidden files (laptop fits)")
print("   file      rho true  rho est  max|dA|  f true / f est                         r true / r est")
for k in range(1, 7):
    tr = gt[f"hidden_{k}"]; p = fits / f"ref_hidden_{k}_k0.json"
    if not p.exists():
        print(f"   hidden_{k}  (no fit {p.name})")
        continue
    r = json.loads(p.read_text())
    A = np.asarray(r["branching_matrix"], float)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    dA = np.abs(A - np.asarray(tr["branching_matrix"])).max()
    print(f"   hidden_{k}  {tr['spectral_radius']:.3f}     {rho:.3f}    {dA:.3f}    "
          f"{np.round(tr['endogenous_fraction'], 3).tolist()} / {np.round(r['endogenous_fraction'], 3).tolist()}  "
          f"{np.round(tr['released_fraction'], 3).tolist()} / {np.round(r['released_fraction'], 3).tolist()}")
