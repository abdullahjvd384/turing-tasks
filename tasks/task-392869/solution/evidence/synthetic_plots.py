"""Text plots of the synthetic data and the reference's estimates against the truth (README, Generation).

  1. trades per 6-hour block over the 30 days (sparkline) for each development dataset: the daily cycle and the
     hidden activity level;
  2. lag from each trade to the previous trade (log bins): the follow-on window (< 2 s) above the reaction tail;
  3. the crux on the hidden specifications: decisions evoked per primary and per follow-on trade (generating
     matrices weighted by the recorded trades of each role), the follow-on share of trades and of the parents of
     evoked decisions (generator labels);
  4. reference estimates against the truth on the six hidden files (stored fit outputs).

usage: python synthetic_plots.py <task_dir> <fits_dir>   (fits_dir holds ref_k0_hidden_<i>.json)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

task, fits = Path(sys.argv[1]), Path(sys.argv[2])
spec_ = importlib.util.spec_from_file_location("gen", task / "tests" / "generate_data.py")
gen = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(gen)
BARS = " .:-=+*#%@"


def spark(v):
    v = np.asarray(v, float)
    k = np.clip(((v - v.min()) / max(v.max() - v.min(), 1e-12) * (len(BARS) - 1)).round().astype(int), 0, len(BARS) - 1)
    return "".join(BARS[x] for x in k)


print("1. Trades per 6-hour block, days 1-30 (min .. max of the blocks)")
for d in (1, 2, 3):
    t = np.loadtxt(task / f"environment/data/dataset_{d}/trades.csv", delimiter=",", skiprows=1)[:, 0]
    c = np.bincount((t // 21600).astype(int), minlength=120)[:120]
    print(f"   dataset_{d} |{spark(c)}| {c.min()}..{c.max()}")

print("\n2. Lag to the previous trade, all development trades (share of trades per bin)")
edges = [0, 0.01, 0.1, 0.5, 1, 2, 5, 20, 60, 200, 600, 1e9]
lags = np.concatenate([np.diff(np.loadtxt(task / f"environment/data/dataset_{d}/trades.csv", delimiter=",",
                                           skiprows=1)[:, 0]) for d in (1, 2, 3)])
h, _ = np.histogram(lags, edges)
for lo, hi, n in zip(edges[:-1], edges[1:], h):
    share = n / len(lags)
    print(f"   {lo:>6g} - {hi:<6g} s {'#' * int(round(share * 120)):<40s} {share:.3f}")

print("\n3. Evoked decisions per trade by the trade's role (hidden specifications, generator labels)")
print("   file      per primary  per follow-on  ratio  follow-on share of trades  of parents of evoked decisions")
for k in range(1, 7):
    spec = gen.SPECS[f"hidden/dataset_{k}"]
    t, inst, role, endo, prole = gen.simulate(spec, np.random.default_rng(spec["seed"]))
    P, F = np.asarray(spec["BP"]), np.asarray(spec["BL"])
    eP = P.sum(0)[inst[role == 0]].mean(); eF = F.sum(0)[inst[role == 1]].mean()
    ev = (role == 0) & (endo == 1)
    print(f"   hidden_{k}  {eP:11.3f}  {eF:13.3f}  {eF / eP:5.2f}  {(role == 1).mean():25.3f}  {(prole[ev] == 1).mean():.3f}")

print("\n4. Reference (solution/estimate.py) against the truth on the shipped hidden files")
gt = json.loads((task / "tests/data/ground_truth.json").read_text())
print("   file      R true  R est  max|dP|  max|dF|  f true                 f est")
for k in range(1, 7):
    tr = gt[f"hidden_{k}"]; r = json.loads((fits / f"ref_k0_hidden_{k}.json").read_text())
    eP = np.abs(np.asarray(r["primary_response"]) - tr["primary_response"]).max()
    eF = np.abs(np.asarray(r["followon_response"]) - tr["followon_response"]).max()
    print(f"   hidden_{k}  {tr['reflexivity']:.3f}   {r['reflexivity']:.3f}  {eP:.3f}    {eF:.3f}    "
          f"{np.round(tr['endogenous_fraction'], 3).tolist()} {np.round(r['endogenous_fraction'], 3).tolist()}")
