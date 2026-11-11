"""Text plots of the synthetic data and the reference's estimates against the truth (README, Generation).

  1. trades per 6-hour block over the 30 days (sparkline) and the recorded buy share per 6-hour block for each
     development dataset: the daily cycle, the hidden activity level, no drift in the side mix;
  2. side concordance of consecutive trades on the same instrument by their lag (development specifications,
     generator labels): share with equal TRUE sides against share with equal RECORDED sides; the gap is the
     classification error, which dilutes exactly the same-side signal the response split rests on;
  3. the crux on the hidden specifications (truth): reflexivity R against the imbalance reflexivity R_imb, the
     misclassification probabilities and realised shares, the endogenous fractions;
  4. reference estimates against the truth on the six hidden files (stored fit outputs): S, O, R_imb, f, e;
  5. the reference's misclassified_fraction against the realised misclassified share (scatter) and, if its diag
     files are present, its error-repeat estimate kap against the true value.

usage: python synthetic_plots.py <task_dir> <fits_dir>   (fits_dir holds ref_k0_hidden_<i>.json [.diag.json])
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


def dots(pairs, lo, hi, width=50):
    """One line with 'T' at the truth and 'E' at the estimate ('*' when they share a cell) on [lo, hi]."""
    line = ["-"] * (width + 1)
    pos = lambda x: int(round((min(max(x, lo), hi) - lo) / (hi - lo) * width))
    t, e = pos(pairs[0]), pos(pairs[1])
    line[t] = "T"
    line[e] = "*" if e == t else "E"
    return "".join(line)


print("1. Trades per 6-hour block, days 1-30 (min .. max of the blocks), and recorded buy share per block")
for d in (1, 2, 3):
    raw = np.genfromtxt(task / f"environment/data/dataset_{d}/trades.csv", delimiter=",", skip_header=1,
                        dtype=None, encoding="utf-8")
    t = np.array([r[0] for r in raw], float); buy = np.array([r[2] == "buy" for r in raw])
    blk = np.minimum((t // 21600).astype(int), 119)
    c = np.bincount(blk, minlength=120)
    b = np.bincount(blk, weights=buy.astype(float), minlength=120) / np.maximum(c, 1)
    print(f"   dataset_{d} trades |{spark(c)}| {c.min()}..{c.max()}")
    print(f"   dataset_{d} buys   |{spark(b)}| {b.min():.3f}..{b.max():.3f}")

print("\n2. Consecutive trades on the same instrument: share with equal sides by lag (development specifications, "
      "generator labels; # = 2 % above one half)")
edges = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0])
n_tot = np.zeros(len(edges) - 1); eq_true = np.zeros(len(edges) - 1); eq_rec = np.zeros(len(edges) - 1)
for d in (1, 2, 3):
    spec = gen.SPECS[f"dev/dataset_{d}"]
    t, inst, obs, endo, side, flip = gen.simulate(spec, np.random.default_rng(spec["seed"]))
    for i in range(gen.NI):
        sel = np.flatnonzero(inst == i)
        dt = np.diff(t[sel])
        b = np.searchsorted(edges, dt, side="right") - 1
        ok = (b >= 0) & (b < len(edges) - 1)
        n_tot += np.bincount(b[ok], minlength=len(edges) - 1)
        eq_true += np.bincount(b[ok], weights=(side[sel][1:] == side[sel][:-1])[ok].astype(float),
                               minlength=len(edges) - 1)
        eq_rec += np.bincount(b[ok], weights=(obs[sel][1:] == obs[sel][:-1])[ok].astype(float),
                              minlength=len(edges) - 1)
print("   lag (s)     pairs   true sides equal                       recorded sides equal")
for a, b, n, x, y in zip(edges[:-1], edges[1:], n_tot, eq_true, eq_rec):
    st, sr = x / max(n, 1), y / max(n, 1)
    print(f"   {a:5.1f}-{b:<5.1f} {int(n):7d}   {'#' * int(round(max(st - 0.5, 0) / 0.02)):<25s}{st:.3f}   "
          f"{'#' * int(round(max(sr - 0.5, 0) / 0.02)):<25s}{sr:.3f}")

print("\n3. The crux on the hidden specifications (truth; # = 0.02)")
gt = json.loads((task / "tests/data/ground_truth.json").read_text())
print(f"   file      {'R (all evoked decisions)':<38s}{'R_imb (same minus opposite side)':<38s}{'eps':<18s}"
      f"{'realised share':<21s}kap   f")
for i in range(1, 7):
    tr = gt[f"hidden_{i}"]
    print(f"   hidden_{i}  {'#' * int(round(tr['reflexivity'] / 0.02)):<31s}{tr['reflexivity']:.3f}  "
          f"{'#' * int(round(tr['imbalance_reflexivity'] / 0.02)):<31s}{tr['imbalance_reflexivity']:.3f}  "
          f"{np.round(tr['misclassification'], 2)}  {np.round(tr['misclassified_share'], 3)}  "
          f"{tr['error_repeat']:.2f}  {np.round(tr['endogenous_fraction'], 3)}")

print("\n4. Reference (solution/estimate.py) against the truth on the shipped hidden files")
print("   file      max|dS|  max|dO|  R_imb true  est    max|de|  f true                 f est")
est = {}
for i in range(1, 7):
    tr = gt[f"hidden_{i}"]; e = est[i] = json.loads((fits / f"ref_k0_hidden_{i}.json").read_text())
    dS = np.abs(np.asarray(e["same_side_response"]) - tr["same_side_response"]).max()
    dO = np.abs(np.asarray(e["opposite_side_response"]) - tr["opposite_side_response"]).max()
    de = np.abs(np.asarray(e["misclassified_fraction"]) - tr["misclassified_share"]).max()
    print(f"   hidden_{i}  {dS:.3f}    {dO:.3f}    {tr['imbalance_reflexivity']:.3f}       "
          f"{e['imbalance_reflexivity']:.3f}  {de:.3f}    {np.round(tr['endogenous_fraction'], 3)}  "
          f"{np.round(e['endogenous_fraction'], 3)}")
print("   R_imb on 0 .. 0.4 (T truth, E estimate, * same cell):")
for i in range(1, 7):
    print(f"   hidden_{i}  |{dots((gt[f'hidden_{i}']['imbalance_reflexivity'], est[i]['imbalance_reflexivity']), 0.0, 0.4)}|")
print("   diagonal S[i][i] and O[i][i] on 0 .. 0.3 (T truth, E estimate):")
for i in range(1, 7):
    tr = gt[f"hidden_{i}"]; e = est[i]
    for a in range(gen.NI):
        print(f"   hidden_{i} S[{a}][{a}] |{dots((tr['same_side_response'][a][a], e['same_side_response'][a][a]), 0.0, 0.3, 40)}|"
              f"  O[{a}][{a}] |{dots((tr['opposite_side_response'][a][a], e['opposite_side_response'][a][a]), 0.0, 0.3, 40)}|")

print("\n5. Misclassification: reference misclassified_fraction (vertical) against the realised misclassified share "
      "(horizontal), 0.05 .. 0.25 on both axes; digits = hidden file, '.' = the diagonal")
W, H, lo, hi = 48, 20, 0.05, 0.25
grid = [[" "] * (W + 1) for _ in range(H + 1)]
for k in range(W + 1):
    grid[H - int(round(k / W * H))][k] = "."
pts, kaps = [], []
for i in range(1, 7):
    tr = gt[f"hidden_{i}"]
    for a in range(gen.NI):
        x, y = tr["misclassified_share"][a], est[i]["misclassified_fraction"][a]
        pts.append((i, a, x, y))
        cx = int(round((min(max(x, lo), hi) - lo) / (hi - lo) * W))
        cy = int(round((min(max(y, lo), hi) - lo) / (hi - lo) * H))
        grid[H - cy][cx] = str(i)
    dg = fits / f"ref_k0_hidden_{i}.diag.json"
    if dg.exists():
        kaps.append((i, tr["error_repeat"], json.loads(dg.read_text()).get("kap", float("nan"))))
for r, row in enumerate(grid):
    yv = hi - r / H * (hi - lo)
    print(f"   {yv:5.3f} |" + "".join(row))
print("         +" + "-" * (W + 1))
print(f"          {lo:.2f}{' ' * (W - 8)}{hi:.2f}")
print(f"   worst |misclassified_fraction - realised share| {max(abs(y - x) for _, _, x, y in pts):.4f}")
if kaps:
    print("   error repeat kap true / reference estimate (diag files): "
          + ", ".join(f"hidden_{i} {a:.2f} / {b:.3f}" for i, a, b in kaps))
