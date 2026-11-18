"""Text plots of the synthetic data and the reference's estimates against the truth (README, Generation).

  1. trades per 6-hour block over the 30 days (sparkline) for each development dataset: the daily cycle and the
     hidden activity level;
  2. pair-lag density of the development trades (all ordered pairs within 600 s, log bins), relative to the density
     of a homogeneous process with the same rate: the burst window (< 2 s) and the reaction tail;
  3. the supersession crux, from the generator's labels (development specifications re-simulated with their seeds):
     per lag bin, realised reactions divided by the potential reactions the kernel would give if no trade were ever
     superseded (sum over trades x on j of sum_i B[i][j] x the kernel mass of the bin): the share of reactions that
     survive to that lag, falling with the lag because ever more parents are superseded; and the distribution of the
     time a trade stays live;
  4. the truth on the six hidden files: endogenous, abandoned and further-trade shares per instrument;
  5. reference estimates against the truth on the six hidden files (stored laptop fits).

usage: python synthetic_plots.py [task_dir] [fits_dir] > synthetic_plots.txt
       (fits_dir holds hidden_<h>_k0.json of the reference; default dev/task-404488/v3cal/fits/ref)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
task = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
fits = Path(sys.argv[2]) if len(sys.argv) > 2 else task.parents[1] / "dev" / "task-404488" / "v3cal" / "fits" / "ref"
spec_ = importlib.util.spec_from_file_location("gen", task / "tests" / "generate_data.py")
gen = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(gen)
T_END = gen.N_DAYS * gen.DAY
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
    rate = len(t) / T_END
    cum = np.array([pairs_upto(t, e) if e > 0 else 0 for e in edges], float)
    dens[d] = np.diff(cum) / (len(t) * rate * np.diff(edges))
for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
    cells = "  ".join(f"{dens[d][b]:9.1f}" for d in DATA)
    print(f"   {lo:>6g} - {hi:<6g} {cells}  {'#' * int(min(60, round(10 * np.log10(max(dens[1][b], 1.0)))))}")

print("\n3. Supersession in the development data (generator labels): realised reactions / potential reactions by lag")
lag_edges = np.array([0.05, 0.5, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0, 300.0, 600.05])
live_edges = np.array([0.0, 0.5, 2.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, np.inf])
for d, (t, inst) in DATA.items():
    spec = gen.SPECS[f"dev/dataset_{d}"]
    sim = gen.simulate(spec, np.random.default_rng(spec["seed"]))
    o = np.lexsort((sim["inst"], np.round(sim["t"], 3)))
    same = (sim["t"].size == t.size and float(np.abs(np.round(sim["t"], 3)[o] - t).max()) < 1e-6
            and np.array_equal(sim["inst"][o], inst))
    print(f"   dataset_{d}: re-simulation reproduces the file: {same}")
    ts, ins, kind, leg, par, sup = (sim[x] for x in ("t", "inst", "kind", "leg", "parent", "sup"))
    B = np.asarray(spec["B"], float)
    evo = (kind == gen.EVO) & ~leg
    dl = ts[evo] - ts[par[evo]]
    realised = np.histogram(dl, lag_edges)[0].astype(float)
    potential = np.zeros(lag_edges.size - 1)
    for j in range(gen.D):
        cdf = gen.lomax_cdf(lag_edges, spec["c"][j], spec["g"][j])
        potential += float(B[:, j].sum()) * int((ins == j).sum()) * np.diff(cdf)
    print("     lag (s)           realised  potential  surviving share  (bar: share)")
    for (lo, hi), r, p in zip(zip(lag_edges[:-1], lag_edges[1:]), realised, potential):
        share = r / p if p > 0 else float("nan")
        print(f"     {lo:>6g} - {hi:<7g} {int(r):9d}  {p:9.0f}  {share:15.3f}  {'#' * int(round(40 * min(share, 1.5)))}")
    live = sup + gen.LAT - ts
    h = np.histogram(live, live_edges)[0] / ts.size
    print("     time a trade stays live (s): " + "  ".join(
        f"{lo:g}-{hi:g}: {v:.3f}" for lo, hi, v in zip(live_edges[:-1], live_edges[1:], h)))

print("\n4. Truth on the hidden files: shares of each instrument's trades (endogenous / abandoned / further trades)")
gt = json.loads((task / "tests/data/ground_truth.json").read_text())
for k in range(1, 7):
    tr = gt[f"hidden_{k}"]
    cells = "  ".join(f"{e:.3f}/{a:.3f}/{l:.3f}" for e, a, l in
                      zip(tr["endogenous_fraction"], tr["abandoned_share"], tr["leg_share"]))
    print(f"   hidden_{k}  trades {tr['n_trades']:6d}  rho {tr['spectral_radius']:.3f}  {cells}")

print("\n5. Reference (solution/estimate.py) against the truth on the shipped hidden files (laptop fits)")
print("   file      rho true  rho est  max|dA|  f true / f est                         q true / q est")
for k in range(1, 7):
    tr = gt[f"hidden_{k}"]; p = fits / f"hidden_{k}_k0.json"
    if not p.exists():
        print(f"   hidden_{k}  (no fit {p.name})")
        continue
    r = json.loads(p.read_text())
    A = np.asarray(r["branching_matrix"], float)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    dA = np.abs(A - np.asarray(tr["branching_matrix"])).max()
    print(f"   hidden_{k}  {tr['spectral_radius']:.3f}     {rho:.3f}    {dA:.3f}    "
          f"{np.round(tr['endogenous_fraction'], 3).tolist()} / {np.round(r['endogenous_fraction'], 3).tolist()}  "
          f"{np.round(tr['abandoned_share'], 3).tolist()} / {np.round(r['abandoned_share'], 3).tolist()}")
