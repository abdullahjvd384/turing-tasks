"""Text plots of the synthetic data and the reference's estimates against the truth (README, Generation).

  1. events per 6-hour block over the ten epochs (sparkline, drains left out) for each development dataset and
     type: the daily cycle and the hidden load level; 1b. the correlation between types of their de-seasonalised
     30-minute counts (the common load factor), against the generator's correlation of the log levels;
  2. the recording crux in the data: alerts per second at signed lags (alert time - record time) around the type-2
     rows, and the share of type-2 rows inserted exactly 60.000 s after an alert (held by the gate);
  3. from the generator (development specifications re-simulated with their seeds, which reproduces the shipped
     files; true start times and causes known): the recording delay (record - true start) of actions followed by an
     alert within 30 s of their start against actions that are not, and the share of action-caused alerts that
     precede their parent's record (reversed order);
  4. the truth on the six hidden files: spectral radius and caused fractions;
  5. reference estimates against the truth on the six hidden files (stored laptop fits).

usage: python synthetic_plots.py [task_dir] [fits_dir] > synthetic_plots.txt
       (fits_dir holds ref_h<h>_k0.json; default dev/task-381775/v2/out)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
task = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1]
fits = Path(sys.argv[2]) if len(sys.argv) > 2 else task.parents[1] / "dev" / "task-381775" / "v2" / "out"
spec_ = importlib.util.spec_from_file_location("gen", task / "tests" / "generate_data.py")
gen = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(gen)
BARS = " .:-=+*#%@"
EPOCHS = gen.epochs()


def spark(v):
    v = np.asarray(v, float)
    k = np.clip(((v - v.min()) / max(v.max() - v.min(), 1e-12) * (len(BARS) - 1)).round().astype(int), 0, len(BARS) - 1)
    return "".join(BARS[x] for x in k)


def load(d):
    a = np.loadtxt(task / f"environment/data/dataset_{d}/events.csv", delimiter=",", skiprows=1)
    return a[:, 0], a[:, 1].astype(int)


def blocks(t, width):
    """Counts per block of `width` s inside the epochs (drains left out), epoch after epoch."""
    out = []
    for a, b in EPOCHS:
        n = int(round((b - a) / width))
        out.append(np.bincount(((t[(t >= a) & (t < b)] - a) // width).astype(int), minlength=n)[:n])
    return np.concatenate(out)


DATA = {d: load(d) for d in (1, 2, 3)}

print("1. Events per 6-hour block over the ten 72-h epochs (drains left out; min .. max of the blocks)")
for d, (t, k) in DATA.items():
    for i in range(3):
        c = blocks(t[k == i], 21600)
        print(f"   dataset_{d} type {i} |{spark(c)}| {c.min()}..{c.max()}")

print("\n1b. The common load factor in the data: correlation between types of their 30-minute counts, each divided by")
print("    its own mean for that half-hour of the day (daily cycle removed); the generator's correlation of log L_i and")
print("    log L_k for comparison (cross-excitation also correlates the counts; type 2 is counted at its record time)")
print("    dataset    pairs (0,1)  (0,2)  (1,2)   design corr(log L_i, log L_k)")
for d, (t, k) in DATA.items():
    c = np.stack([blocks(t[k == i], 1800) for i in range(3)]).astype(float)
    slot = np.concatenate([((a + np.arange(int((b - a) // 1800)) * 1800) % gen.DAY // 1800).astype(int)
                           for a, b in EPOCHS])
    norm = np.stack([c[i] / np.maximum(np.bincount(slot, weights=c[i], minlength=48)[slot]
                                       / np.maximum(np.bincount(slot, minlength=48)[slot], 1), 1e-9) for i in range(3)])
    r = np.corrcoef(norm)
    lv = gen.SPECS[f"dev/dataset_{d}"]["level"]
    design = lv["common"]["sd"] ** 2 / (lv["common"]["sd"] ** 2 + lv["idio"]["sd"] ** 2)
    print(f"    dataset_{d}         {r[0, 1]:.3f}  {r[0, 2]:.3f}  {r[1, 2]:.3f}   {design:.3f}")

print("\n2. Alerts per second at signed lags (alert time - record time) around the type-2 rows, relative to the mean")
print("   alert rate (1 = no association). Recorded order is not causal order: alerts pile up BEFORE the records.")
edges = np.array([-120.0, -90, -60.5, -59.5, -45, -30, -15, -5, -1, 0, 1, 5, 15, 30, 60, 120])
print("   lag bin (s)        " + "  ".join(f"dataset_{d}" for d in DATA))
rel = {}
for d, (t, k) in DATA.items():
    al = np.sort(t[k < 2]); rec = t[k == 2]
    rate = len(al) / sum(b - a for a, b in EPOCHS)
    cnt = [int((np.searchsorted(al, rec + hi, side="left") - np.searchsorted(al, rec + lo, side="left")).sum())
           for lo, hi in zip(edges[:-1], edges[1:])]
    rel[d] = np.asarray(cnt) / (len(rec) * rate * np.diff(edges))
for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
    cells = "  ".join(f"{rel[d][b]:9.2f}" for d in DATA)
    print(f"   {lo:>6g} .. {hi:<6g} {cells}  {'#' * int(min(60, round(4 * rel[1][b])))}")
for d, (t, k) in DATA.items():
    al = np.sort(t[k < 2]); rec = t[k == 2]
    p = np.searchsorted(al, rec, side="left") - 1
    held = (p >= 0) & (np.abs(rec - al[np.maximum(p, 0)] - gen.Q_BUSY) < 2e-3)
    print(f"   dataset_{d}: {held.mean():.3f} of the type-2 rows lie exactly 60.000 s after an alert (held by the gate)")

print("\n3. The recording delay depends on the cascade (generator re-simulation: true start times known)")
print("   record - true start (s) of actions with an alert within 30 s after their start vs actions without one;")
print("   reversed: share of action-caused alerts recorded BEFORE their parent's record (nearest action before the")
print("   alert in true time as the parent proxy, among alerts caused within 30 s of an action start)")
for d in DATA:
    spec = gen.SPECS[f"dev/dataset_{d}"]
    tt, rr, kk, cc = gen.simulate(spec, spec["seed"])
    same = np.array_equal(np.round(rr, 3), DATA[d][0]) and np.array_equal(kk, DATA[d][1])
    act = np.flatnonzero(kk == 2); als = np.sort(tt[kk < 2])
    start = tt[act]; delay = rr[act] - start
    nxt = np.searchsorted(als, start, side="right")
    followed = (nxt < len(als)) & (als[np.minimum(nxt, len(als) - 1)] - start <= 30.0)
    q = lambda x: f"median {np.median(x):6.1f}, 75th pct {np.quantile(x, .75):6.1f}"
    ta = tt[(kk < 2) & (cc == 1)]
    order = np.argsort(start)
    j = np.searchsorted(start[order], ta, side="right") - 1
    ok = (j >= 0) & (ta - start[order][np.maximum(j, 0)] <= 30.0)
    rev = float(np.mean(ta[ok] < rr[act][order][j[ok]])) if ok.any() else float("nan")
    print(f"   dataset_{d} (re-simulation reproduces the file: {same}): followed by an alert ({followed.sum()}): "
          f"{q(delay[followed])}; not followed ({(~followed).sum()}): {q(delay[~followed])}; reversed {rev:.3f}")

print("\n4. Truth on the hidden files")
gt = json.loads((task / "tests/data/ground_truth.json").read_text())
for h in range(1, 7):
    tr = gt[f"hidden_{h}"]
    print(f"   hidden_{h}  events {tr['n_events']:6d}  rho {tr['spectral_radius']:.3f}  caused fraction "
          + " ".join(f"{x:.3f}" for x in tr["caused_fraction"]))

print("\n5. Reference (solution/estimate.py) against the truth on the shipped hidden files (laptop fits)")
print("   file      rho true  rho est  max|dA|  A[0][2] true/est  A[2][0] true/est  caused fraction true / est")
for h in range(1, 7):
    tr = gt[f"hidden_{h}"]; p = fits / f"ref_h{h}_k0.json"
    if not p.exists():
        print(f"   hidden_{h}  (no fit {p.name})")
        continue
    r = json.loads(p.read_text())
    A = np.asarray(r["cascade_matrix"], float); At = np.asarray(tr["cascade_matrix"])
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    print(f"   hidden_{h}  {tr['spectral_radius']:.3f}     {rho:.3f}    {np.abs(A - At).max():.3f}    "
          f"{At[0, 2]:.2f} / {A[0, 2]:.3f}     {At[2, 0]:.2f} / {A[2, 0]:.3f}     "
          f"{np.round(tr['caused_fraction'], 3).tolist()} / {np.round(r['caused_fraction'], 3).tolist()}")
