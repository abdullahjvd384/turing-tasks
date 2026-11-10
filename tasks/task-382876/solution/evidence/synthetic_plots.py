"""Text plots of the synthetic data and the reference's estimates against the truth (README, Generation).

  1. trades per 6-hour block over the 30 days (sparkline) for each development dataset: the daily cycle and the
     hidden activity level;
  2. lag from each trade to the previous trade (log bins): the burst window (< 2 s) above the reaction tail;
  3. true decisions evoked per trade by cause (from the generator's cause labels, regenerated): the crux;
  4. reference estimates against the truth on the six hidden files (from the stored fit outputs).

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
lags = []
for d in (1, 2, 3):
    t = np.loadtxt(task / f"environment/data/dataset_{d}/trades.csv", delimiter=",", skiprows=1)[:, 0]
    lags.append(np.diff(t))
lags = np.concatenate(lags)
h, _ = np.histogram(lags, edges)
for lo, hi, n in zip(edges[:-1], edges[1:], h):
    share = n / len(lags)
    print(f"   {lo:>6g} - {hi:<6g} s {'#' * int(round(share * 120)):<40s} {share:.3f}")

print("\n3. True decisions evoked per trade, by the cause of the trade (hidden specifications, generator labels)")
print("   file      per exogenous trade  per endogenous trade  ratio   (column sums of B0 and B1 weighted by trades)")
for k in range(1, 7):
    spec = gen.SPECS[f"hidden/dataset_{k}"]
    times, inst, role = gen.simulate(spec, np.random.default_rng(spec["seed"]))
    exo = np.isin(role, (0, 1))
    B0, B1 = np.asarray(spec["B0"]), np.asarray(spec["B1"])
    e0 = B0.sum(0)[inst[exo]].mean(); e1 = B1.sum(0)[inst[~exo]].mean()
    print(f"   hidden_{k}  {e0:19.3f}  {e1:20.3f}  {e0 / e1:5.2f}")

print("\n4. Reference (solution/estimate.py) against the truth on the shipped hidden files")
gt = json.loads((task / "tests/data/ground_truth.json").read_text())
print("   file      R true  R est  R pooled(true)  max|dB0|  max|dB1|  f true            f est")
for k in range(1, 7):
    t = gt[f"hidden_{k}"]; r = json.loads((fits / f"ref_k0_hidden_{k}.json").read_text())
    e0 = np.abs(np.asarray(r["exogenous_response"]) - t["exogenous_response"]).max()
    e1 = np.abs(np.asarray(r["endogenous_response"]) - t["endogenous_response"]).max()
    print(f"   hidden_{k}  {t['reflexivity']:.3f}   {r['reflexivity']:.3f}  {t['reflexivity_pooled']:.3f}           "
          f"{e0:.3f}     {e1:.3f}     {np.round(t['endogenous_fraction'], 3).tolist()} {np.round(r['endogenous_fraction'], 3).tolist()}")
