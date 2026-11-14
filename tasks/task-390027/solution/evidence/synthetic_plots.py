"""Text plots of the synthetic data and the reference's estimates against the truth (README, Generation).

  1. trades per 6-hour block over the 30 days (sparkline) for each development dataset: the daily cycle and the
     hidden activity level;
  2. cross-instrument lag profile (development datasets): all pairs of trades on different instruments within 10 s,
     split by the generator labels into common-shock siblings and parent -> evoked-primary pairs; 2b. the signed lag
     between the two instruments of each sibling pair (instrument-specific trigger lags: one-sided offsets);
  3. the crux on the hidden specifications: share of trades in common-shock decisions, and how much of the
     co-timed cross-instrument activity within 5 s comes from common shocks rather than contagion (generator labels);
  4. reference estimates against the truth on the six hidden files (stored fit outputs);
  5. trigger sessions: common-shock primary trades per 10-minute block on the hidden specifications, their dispersion
     (variance / mean; about 1 for a Poisson stream of clusters of the same sizes) and a sparkline of day 1.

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


def cross_lags(t, inst, w=10.0):
    """Signed lags t_l - t_k for all pairs of trades on different instruments with |lag| <= w (k < l in time)."""
    out = []; lo = 0
    for l in range(len(t)):
        while t[l] - t[lo] > w:
            lo += 1
        for k in range(lo, l):
            if inst[k] != inst[l]:
                out.append((k, l, t[l] - t[k]))
    return out


print("1. Trades per 6-hour block, days 1-30 (min .. max of the blocks)")
for d in (1, 2, 3):
    t = np.loadtxt(task / f"environment/data/dataset_{d}/trades.csv", delimiter=",", skiprows=1)[:, 0]
    c = np.bincount((t // 21600).astype(int), minlength=120)[:120]
    print(f"   dataset_{d} |{spark(c)}| {c.min()}..{c.max()}")

print("\n2. Pairs of trades on different instruments by lag |dt| (development specifications, generator labels; "
      "counts per 0.5-s bin, burst follow-on pairs excluded)")
edges = np.arange(0.0, 10.01, 0.5)
tot_sh = np.zeros(len(edges) - 1); tot_ev = np.zeros(len(edges) - 1); tot_bg = np.zeros(len(edges) - 1)
for d in (1, 2, 3):
    spec = gen.SPECS[f"dev/dataset_{d}"]
    t, inst, endo, kind, _ = gen.simulate(spec, np.random.default_rng(spec["seed"]))
    pr = cross_lags(t, inst)
    k = np.array([p[0] for p in pr]); l = np.array([p[1] for p in pr]); lag = np.array([p[2] for p in pr])
    both_shock = (kind[k] == 1) & (kind[l] == 1)
    later_evoked = kind[l] == 2
    tot_sh += np.histogram(lag[both_shock], edges)[0]
    tot_ev += np.histogram(lag[later_evoked & ~both_shock], edges)[0]
    tot_bg += np.histogram(lag[~both_shock & ~later_evoked], edges)[0]
    if d == 1:
        sib1 = {(0, 1): [], (0, 2): [], (1, 2): []}
        for kk, ll, lg in pr:
            if kind[kk] == 1 and kind[ll] == 1 and lg <= 5.0:
                a, b = sorted((inst[kk], inst[ll]))
                sib1[(a, b)].append(lg if inst[ll] == b else -lg)
sc = max(tot_sh.max(), tot_ev.max()) / 30.0
print("   |dt| (s)   both trades in shock decisions        later trade endogenous (evoked)       other pairs")
for a, b, x, y, z in zip(edges[:-1], edges[1:], tot_sh, tot_ev, tot_bg):
    print(f"   {a:4.1f}-{b:<4.1f} {'#' * int(round(x / sc)):<30s}{int(x):6d}  {'#' * int(round(y / sc)):<30s}{int(y):6d}  {int(z):6d}")

print("\n2b. Development dataset_1: signed lag t(j) - t(i) of shock-sibling pairs within 5 s, i < j (0.5-s bins, -5 to 5 s);"
      " instrument-specific trigger lags make each pair one-sided")
for key, v in sib1.items():
    h = np.histogram(v, np.arange(-5.0, 5.01, 0.5))[0]
    print(f"   {key[0]}->{key[1]} |{spark(h)}| n = {len(v)}, median {np.median(v):+.2f} s")

print("\n3. Common shocks on the hidden specifications (generator labels)")
print("   file      shock share of trades     triggers with >= 2 decisions   pairs |dt| <= 5 s on different instruments:"
      " share both in shock decisions")
for i in range(1, 7):
    spec = gen.SPECS[f"hidden/dataset_{i}"]
    t, inst, endo, kind, nsh = gen.simulate(spec, np.random.default_rng(spec["seed"]))
    pr = cross_lags(t, inst, 5.0)
    k = np.array([p[0] for p in pr]); l = np.array([p[1] for p in pr])
    both = ((kind[k] == 1) & (kind[l] == 1)).mean()
    print(f"   hidden_{i}  {np.round([(kind[inst == a] == 1).mean() for a in range(3)], 3)}   {nsh:27d}   {both:.3f}")

print("\n4. Reference (solution/estimate.py) against the truth on the shipped hidden files")
gt = json.loads((task / "tests/data/ground_truth.json").read_text())
print("   file      R true  R est  max|dB|  f true                 f est                  s true                 s est")
for i in range(1, 7):
    tr = gt[f"hidden_{i}"]; e = json.loads((fits / f"ref_k0_hidden_{i}.json").read_text())
    dB = np.abs(np.asarray(e["response_matrix"]) - tr["response_matrix"]).max()
    print(f"   hidden_{i}  {tr['reflexivity']:.3f}   {e['reflexivity']:.3f}  {dB:.3f}    "
          f"{np.round(tr['endogenous_fraction'], 3)}  {np.round(e['endogenous_fraction'], 3)}  "
          f"{np.round(tr['shock_fraction'], 3)}  {np.round(e['shock_fraction'], 3)}")

print("\n5. Trigger sessions on the hidden specifications: common-shock primary trades per 10-minute block")
print("   file      active / idle means (s)  mean per block  variance / mean   day 1 (144 blocks)")
for i in range(1, 7):
    spec = gen.SPECS[f"hidden/dataset_{i}"]
    t, inst, endo, kind, nsh = gen.simulate(spec, np.random.default_rng(spec["seed"]))
    c = np.bincount((t[kind == 1] // 600).astype(int), minlength=4320)[:4320]
    print(f"   hidden_{i}  {spec['shock']['on']:5.0f} / {spec['shock']['off']:5.0f}        {c.mean():8.2f}       {c.var() / c.mean():8.2f}"
          f"     |{spark(c[:144])}|")
