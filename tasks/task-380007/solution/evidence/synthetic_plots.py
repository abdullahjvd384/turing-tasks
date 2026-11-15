"""Text plots of the synthetic data and the reference's estimates against the truth (README, Generation).

  1. trades per 6-hour block over the 30 days (sparkline) for each development dataset: the daily cycle and the
     hidden activity level; 1b. the correlation between instruments of their de-seasonalised 30-minute trade
     counts (the common activity factor);
  2. pair-lag density of the development trades (all ordered pairs within 600 s, log bins), relative to the density
     of a homogeneous process with the same rate: the leg window (< 2 s) and the reaction tail;
  3. the damping crux in the generator's labels (development specifications re-simulated with their seeds, which
     reproduces the shipped files): trades per second in lag bins after exogenous trades and after endogenous
     trades, minus the same density after random times, and their ratio. By construction a trade's own direct
     response is kappa times smaller after an endogenous trade, yet this ratio stays near 1: an endogenous trade
     sits inside a cluster whose other members (its parent, siblings and their offspring) react in the same lag
     bins, so even with the true labels naive conditioning does not show kappa (and the record has no labels);
  4. the truth on the six hidden files: endogenous and leg shares per instrument, kappa, rho(A_X), rho(A_N);
  5. reference estimates against the truth on the six hidden files (stored laptop fits), with the shared-fertility
     and first-generation controls for comparison.

usage: python synthetic_plots.py [task_dir] [fits_dir] > synthetic_plots.txt
       (fits_dir holds <method>_hidden_<h>_k0.json; default dev/task-380007/cal/out)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
task = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
fits = Path(sys.argv[2]) if len(sys.argv) > 2 else task.parents[1] / "dev" / "task-380007" / "cal" / "out"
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


def after_density(t, origins, edges):
    """Trades per second in each lag bin (edges[b], edges[b+1]] after the given origin times (mean per origin)."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        n = np.searchsorted(t, origins + hi, side="right") - np.searchsorted(t, origins + lo, side="right")
        out.append(n.sum() / (len(origins) * (hi - lo)))
    return np.asarray(out)


DATA = {d: load(d) for d in (1, 2, 3)}

print("1. Trades per 6-hour block, days 1-30 (min .. max of the blocks)")
for d, (t, _) in DATA.items():
    c = np.bincount((t // 21600).astype(int), minlength=120)[:120]
    print(f"   dataset_{d} |{spark(c)}| {c.min()}..{c.max()}")

print("\n1b. The common activity factor in the data: correlation between instruments of their 30-minute trade counts,")
print("    each divided by its own mean for that half-hour of the day (daily cycle removed); the generator's")
print("    correlation of log L_i and log L_k for comparison (cross-excitation and cross-instrument legs add to the")
print("    count correlation)")
print("    dataset    pairs (0,1)  (0,2)  (1,2)   design corr(log L_i, log L_k)")
for d, (t, inst) in DATA.items():
    nb = int(gen.T_END // 1800)
    c = np.stack([np.bincount((t[inst == i] // 1800).astype(int), minlength=nb)[:nb] for i in range(3)]).astype(float)
    slot = np.arange(nb) % 48
    norm = np.stack([c[i] / np.maximum(np.bincount(slot, weights=c[i], minlength=48)[slot] / (nb / 48), 1e-9)
                     for i in range(3)])
    r = np.corrcoef(norm)
    sp = gen.SPECS[f"dev/dataset_{d}"]
    design = sp["C"]["sd"] ** 2 / (sp["C"]["sd"] ** 2 + sp["Dq"]["sd"] ** 2)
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

print("\n3. The damping crux in the generator's labels: excess trades per second after exogenous / endogenous trades")
print("   (density after the trades minus the density after 50,000 random times; legs excluded: lags above 2 s).")
print("   A trade's own direct response is kappa times smaller after an endogenous trade; the ratio below also counts")
print("   the reactions of the rest of its cluster, so it stays near 1.")
lag = np.array([2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 600.0])
for d, (t, inst) in DATA.items():
    sp = gen.SPECS[f"dev/dataset_{d}"]
    ts, ins, cause = gen.simulate(sp, np.random.default_rng(sp["seed"]))
    same = len(ts) == len(t) and np.array_equal(np.round(ts, 3), t) and np.array_equal(ins, inst)
    rnd = np.sort(np.random.default_rng(1).uniform(0.0, gen.T_END - 600.0, 50000))
    base = after_density(t, rnd, lag)
    keep = t < gen.T_END - 600.0
    ex = after_density(t, t[keep & (cause <= 1)], lag) - base
    en = after_density(t, t[keep & (cause >= 2)], lag) - base
    print(f"   dataset_{d}: kappa {sp['kappa']:.2f}; re-simulation reproduces the file: {same}")
    print("     lag bin (s)   excess after exogenous  excess after endogenous  ratio")
    for b, (lo, hi) in enumerate(zip(lag[:-1], lag[1:])):
        ratio = en[b] / ex[b] if ex[b] > 0 else float("nan")
        print(f"     {lo:>5g} - {hi:<5g}  {ex[b]:22.5f}  {en[b]:23.5f}  {ratio:5.2f}  "
              f"{'#' * int(round(40 * min(max(ratio, 0.0), 1.5))) if ratio == ratio else ''}")

print("\n4. Truth on the hidden files: shares of each instrument's trades (endogenous / legs)")
gt = json.loads((task / "tests/data/ground_truth.json").read_text())
for k in range(1, 7):
    tr = gt[f"hidden_{k}"]
    cells = "  ".join(f"{e:.3f}/{l:.3f}" for e, l in zip(tr["endogenous_fraction"], tr["leg_share"]))
    print(f"   hidden_{k}  trades {tr['n_trades']:6d}  kappa {tr['damping']:.2f}  rho(A_X) {tr['response_radius']:.3f}"
          f"  rho(A_N) {tr['feedback_radius']:.3f}  {cells}")

print("\n5. Estimates against the truth on the shipped hidden files (laptop fits): kappa est, rho(damping x matrix) est,")
print("   largest matrix-entry error, largest fraction error; ref = solution/estimate.py, shared = one fertility for")
print("   both causes (kappa forced to 1), firstgen = only exogenous trades evoke (kappa fixed at the floor 0.01)")
print("   file      kappa true | ref               | shared            | firstgen          rho(A_N) true")
for k in range(1, 7):
    tr = gt[f"hidden_{k}"]
    cells = []
    for m in ("ref", "shared", "firstgen"):
        p = fits / f"{m}_hidden_{k}_k0.json"
        if not p.exists():
            cells.append(f"{'(no fit)':17s}"); continue
        r = json.loads(p.read_text())
        A = np.asarray(r["response_matrix"], float); kap = float(r["damping"])
        rho = float(np.max(np.abs(np.linalg.eigvals(kap * A))))
        dA = np.abs(A - np.asarray(tr["response_matrix"])).max()
        df = np.abs(np.asarray(r["endogenous_fraction"]) - np.asarray(tr["endogenous_fraction"])).max()
        cells.append(f"{kap:.2f} {rho:.3f} {dA:.3f} {df:.3f}")
    print(f"   hidden_{k}  {tr['damping']:.2f}       | " + " | ".join(cells) + f"  {tr['feedback_radius']:.3f}")
