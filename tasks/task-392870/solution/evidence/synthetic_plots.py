"""Text plots of the synthetic data and the reference's estimates against the truth (README, Generation).

  1. trades per 6-hour block over the 30 days (sparkline) for each development dataset: daily cycle and level;
  2. the news crux in the generator's labels (development specifications re-simulated with their seeds, which
     reproduces the shipped files): trades per 30-s bin from 2 min before to 12 min after the three largest news
     events of each development dataset, all trades against the trades of news-driven decisions and the endogenous
     trades. A news burst raises activity for minutes and its reactions follow: on the tape it is one cascade;
  3. pair-lag density of the development trades (ordered pairs within 600 s, log bins) relative to a homogeneous
     process of the same rate: the leg window (< 2 s), the reaction head and the minutes-long news excess;
  4. the truth on the six hidden files: endogenous, news and leg shares per instrument, rho(A), news events;
  5. reference estimates against the truth on the six hidden files (stored laptop fits), with the no-news control
     (#393492's model) for comparison.

usage: python synthetic_plots.py [task_dir] [fits_dir] > synthetic_plots.txt
       (fits_dir holds <method>_hidden_<h>_k0.json; default dev/task-392870/out)
"""
import importlib.util
import json
import sys
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
task = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
fits = Path(sys.argv[2]) if len(sys.argv) > 2 else task.parents[1] / "dev" / "task-392870" / "out"
spec_ = importlib.util.spec_from_file_location("gen", task / "tests" / "generate_data.py")
gen = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(gen)
BARS = " .:-=+*#%@"


def spark(v):
    v = np.asarray(v, float)
    k = np.clip(((v - v.min()) / max(v.max() - v.min(), 1e-12) * (len(BARS) - 1)).round().astype(int), 0,
                len(BARS) - 1)
    return "".join(BARS[x] for x in k)


def load(d):
    a = np.loadtxt(task / f"environment/data/dataset_{d}/trades.csv", delimiter=",", skiprows=1)
    return a[:, 0], a[:, 1].astype(int)


def pairs_upto(t, e):
    return int((np.searchsorted(t, t + e, side="right") - np.arange(len(t)) - 1).sum())


print("1. Trades per 6-hour block, days 1-30 (min .. max of the blocks)")
for d in (1, 2, 3):
    t, _ = load(d)
    n = np.bincount((t // 21600).astype(int), minlength=120)[:120]
    print(f"   dataset_{d} |{spark(n)}| {n.min()}..{n.max()}")

print("\n2. Around the three largest news events of each development dataset (generator labels; trades per 30-s bin,"
      "\n   from -2 to +12 min; A = all trades, N = trades of news-driven decisions, E = endogenous trades)")
edges = np.arange(-120.0, 720.0 + 1e-9, 30.0)
for d in (1, 2, 3):
    spec = gen.SPECS[f"dev/dataset_{d}"]
    lab = {}
    t, ins, cause, ne = gen.simulate(spec, np.random.default_rng(spec["seed"]), lab)
    t0, _ = load(d)
    same = len(t) == len(t0) and bool(np.allclose(t, t0))
    tau, size = lab["tau"], lab["size"]
    print(f"   dataset_{d}: {ne} news events; re-simulation reproduces the file: {same}")
    for k in np.argsort(size)[::-1][:3]:
        sel = (t >= tau[k] + edges[0]) & (t < tau[k] + edges[-1])
        x = t[sel] - tau[k]; cz = cause[sel]
        a = np.histogram(x, edges)[0]
        nn = np.histogram(x[np.isin(cz, (4, 5))], edges)[0]
        ee = np.histogram(x[np.isin(cz, (2, 3))], edges)[0]
        print(f"     event at day {tau[k] / 86400:5.2f}, size {size[k]:.2f}")
        print(f"       A |{spark(a)}| max {a.max()}")
        print(f"       N |{spark(nn)}| max {nn.max()}, total {nn.sum()}")
        print(f"       E |{spark(ee)}| max {ee.max()}, total {ee.sum()}")
    print("         (each character one 30-s bin; the news time is the fifth character)")

print("\n3. Pair-lag density of the development trades / density of a homogeneous process of the same rate")
lags = [0.0, 0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 40, 60, 120, 300, 600]
print("   lag bin (s)      " + "  ".join(f"dataset_{d}" for d in (1, 2, 3)))
rows = []
for d in (1, 2, 3):
    t, _ = load(d)
    rate = len(t) / (t[-1] - t[0])
    cum = [pairs_upto(t, e) for e in lags[1:]]
    cnt = np.diff([0] + cum)
    rows.append(cnt / (len(t) * rate * np.diff(lags)))
rows = np.asarray(rows)
for b in range(len(lags) - 1):
    v = rows[:, b]
    print(f"   {lags[b]:>6g} - {lags[b + 1]:<6g} " + "  ".join(f"{x:9.1f}" for x in v) + "  "
          + "#" * int(min(60, 3 * np.log1p(v.mean()) * 3)))

print("\n4. Truth of the six hidden files")
gt = json.loads((task / "tests/data/ground_truth.json").read_text())
print("   file      rho(A)  events  endogenous fraction    news fraction        leg share")
for h in range(1, 7):
    r = gt[f"hidden_{h}"]
    print(f"   hidden_{h}  {r['spectral_radius']:.3f}   {r['n_news_events']:5d}   "
          + " ".join(f"{x:.3f}" for x in r["endogenous_fraction"]) + "    "
          + " ".join(f"{x:.3f}" for x in r["news_fraction"]) + "    "
          + " ".join(f"{x:.3f}" for x in r["leg_share"]))

print("\n5. Estimates against the truth on the six hidden files (stored laptop fits; worst absolute error per check)")
print("   file      method   A entry  rho(A)    endogenous  news")
for h in range(1, 7):
    r = gt[f"hidden_{h}"]
    for m in ("ref", "nonews"):
        f = fits / f"{m}_hidden_{h}_k0.json"
        if not f.is_file():
            continue
        a = json.loads(f.read_text())["answer"]
        A = np.asarray(a["branching_matrix"])
        rho = float(np.max(np.abs(np.linalg.eigvals(A))))
        print(f"   hidden_{h}  {m:7s}  {np.abs(A - np.asarray(r['branching_matrix'])).max():.4f}   "
              f"{rho - r['spectral_radius']:+.4f}   "
              f"{np.abs(np.asarray(a['endogenous_fraction']) - r['endogenous_fraction']).max():.4f}      "
              f"{np.abs(np.asarray(a['news_fraction']) - r['news_fraction']).max():.4f}")
