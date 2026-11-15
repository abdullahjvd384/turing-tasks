"""Text plots of the synthetic data and the reference's estimates against the truth (README, Generation).

  1. trades per 6-hour block over the 30 days (sparkline) for each development dataset: the daily cycle and the
     hidden activity level; 1b. the correlation between instruments of their de-seasonalised 30-minute trade
     counts (the common activity factor);
  2. pair-lag density of the development trades (all ordered pairs within 600 s, log bins), relative to the density
     of a homogeneous process with the same rate: the leg window (< 2 s), the anticipation window (2-60 s) and the
     reaction tail;
  3. the anticipation crux in the data: trades in lead bins before burst-like trades (a trade followed by another
     within 2 s, none within 2 s before it) against the same bins before single trades (none within 2 s on either
     side), per second; and, from the generator's labels (development specifications re-simulated with their seeds,
     which reproduces the shipped files), the share of anticipatory trades in each bin;
  4. the truth on the six hidden files: endogenous, anticipatory and leg shares per instrument;
  5. reference estimates against the truth on the six hidden files (stored laptop fits).

usage: python synthetic_plots.py [task_dir] [fits_dir] > synthetic_plots.txt
       (fits_dir holds ref_hidden_<h>_k0.json; default dev/task-392762/cal/out)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
task = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
fits = Path(sys.argv[2]) if len(sys.argv) > 2 else task.parents[1] / "dev" / "task-392762" / "cal" / "out"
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


def before_counts(t, idx, edges):
    """Trades in each lead bin [edges[b], edges[b+1]) s before the trades idx (summed)."""
    c = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        c.append(int((np.searchsorted(t, t[idx] - lo, side="left") - np.searchsorted(t, t[idx] - hi, side="left")).sum()))
    return np.asarray(c, float)


DATA = {d: load(d) for d in (1, 2, 3)}

print("1. Trades per 6-hour block, days 1-30 (min .. max of the blocks)")
for d, (t, _) in DATA.items():
    c = np.bincount((t // 21600).astype(int), minlength=120)[:120]
    print(f"   dataset_{d} |{spark(c)}| {c.min()}..{c.max()}")

print("\n1b. The common activity factor in the data: correlation between instruments of their 30-minute trade counts,")
print("    each divided by its own mean for that half-hour of the day (daily cycle removed); the generator's")
print("    correlation of log L_i and log L_k for comparison (cross-excitation, cross-instrument legs and")
print("    anticipation add to the count correlation)")
print("    dataset    pairs (0,1)  (0,2)  (1,2)   design corr(log L_i, log L_k)")
for d, (t, inst) in DATA.items():
    nb = int(gen.T_END // 1800)
    c = np.stack([np.bincount((t[inst == i] // 1800).astype(int), minlength=nb)[:nb] for i in range(3)]).astype(float)
    slot = np.arange(nb) % 48
    norm = np.stack([c[i] / np.maximum(np.bincount(slot, weights=c[i], minlength=48)[slot] / (nb / 48), 1e-9)
                     for i in range(3)])
    r = np.corrcoef(norm)
    lv = gen.SPECS[f"dev/dataset_{d}"]["level"]
    design = lv["common"]["sd"] ** 2 / (lv["common"]["sd"] ** 2 + lv["idio"]["sd"] ** 2)
    print(f"    dataset_{d}         {r[0, 1]:.3f}  {r[0, 2]:.3f}  {r[1, 2]:.3f}   {design:.3f}")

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

print("\n3. Trades per second in lead bins before burst-like trades vs before single trades (development data),")
print("   and the share of anticipatory trades among them (generator labels)")
lead = np.array([2.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0])
for d, (t, inst) in DATA.items():
    nxt = np.r_[np.diff(t), np.inf]; prv = np.r_[np.inf, np.diff(t)]
    burst = np.flatnonzero((nxt <= 2.0) & (prv > 2.0))
    single = np.flatnonzero((nxt > 2.0) & (prv > 2.0))
    cb = before_counts(t, burst, lead) / (len(burst) * np.diff(lead))
    cs = before_counts(t, single, lead) / (len(single) * np.diff(lead))
    spec = gen.SPECS[f"dev/dataset_{d}"]
    ts, ins, role = gen.simulate(spec, np.random.default_rng(spec["seed"]))
    same = len(ts) == len(t) and np.array_equal(np.round(ts, 3), t) and np.array_equal(ins, inst)
    share = []
    for lo, hi in zip(lead[:-1], lead[1:]):
        lo_i = np.searchsorted(t, t[burst] - hi, side="left"); hi_i = np.searchsorted(t, t[burst] - lo, side="left")
        sel = np.concatenate([np.arange(a, b) for a, b in zip(lo_i, hi_i)]) if len(burst) else np.array([], int)
        share.append((role[sel] == 4).mean() if same and len(sel) else float("nan"))
    print(f"   dataset_{d}: {len(burst)} burst-like, {len(single)} single trades; re-simulation reproduces the file: {same}")
    print("     lead bin (s)   per s before burst-like  per s before single  ratio  anticipatory share (burst-like)")
    for b, (lo, hi) in enumerate(zip(lead[:-1], lead[1:])):
        print(f"     {lo:>5g} - {hi:<5g}  {cb[b]:22.4f}  {cs[b]:19.4f}  {cb[b] / max(cs[b], 1e-12):5.2f}  {share[b]:.3f}"
              f"  {'#' * int(round(40 * share[b])) if share[b] == share[b] else ''}")

print("\n4. Truth on the hidden files: shares of each instrument's trades (endogenous / anticipatory / legs)")
gt = json.loads((task / "tests/data/ground_truth.json").read_text())
for k in range(1, 7):
    tr = gt[f"hidden_{k}"]
    cells = "  ".join(f"{e:.3f}/{a:.3f}/{l:.3f}" for e, a, l in
                      zip(tr["endogenous_fraction"], tr["anticipatory_fraction"], tr["leg_share"]))
    print(f"   hidden_{k}  trades {tr['n_trades']:6d}  rho {tr['spectral_radius']:.3f}  {cells}")

print("\n5. Reference (solution/estimate.py) against the truth on the shipped hidden files (laptop fits)")
print("   file      rho true  rho est  max|dA|  f true / f est                         a true / a est")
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
          f"{np.round(tr['anticipatory_fraction'], 3).tolist()} / {np.round(r['anticipatory_fraction'], 3).tolist()}")
