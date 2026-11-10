"""Text plots of the synthetic development data, from the data files alone (no fitting), and optionally the
comparison of the reference's estimate with the generator's values.
usage: python synthetic_plots.py <dataset_dir> <window start s> <bin s> <number of bins> [<truth.json> <estimate.json>]
<truth.json> is one dataset's record (generate_data.py's truth record); <estimate.json> the reference's deliverable."""
import csv
import json
import sys

import numpy as np

d = sys.argv[1]
t0, width, nb = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
rows = list(csv.DictReader(open(f"{d}/calls.csv")))
t = np.array([float(r["time"]) for r in rows])
k = np.array([int(r["species"]) for r in rows])
edges = t0 + width * np.arange(nb + 1)
H = np.array([np.histogram(t[k == j], edges)[0] for j in range(3)])
print("PLOT 1. Recorded calls per bin, one column per species (0, 1, 2), then all three as a bar.")
for b in range(nb):
    print(f"{(edges[b] - t0) / 3600:5.2f} h |{H[0, b]:3d} {H[1, b]:3d} {H[2, b]:3d} | " + "#" * int(H[:, b].sum()))
day = ((t % 86400.0) / 3600.0).astype(int)
cnt = np.bincount(day, minlength=24)
print("PLOT 2. Recorded calls per clock hour, all days and species (bar: share of the busiest hour).")
for h in range(24):
    print(f"{h:02d}:00 {cnt[h]:6d} |" + "#" * int(round(50 * cnt[h] / cnt.max())))
print("PLOT 3. Share of calls followed by a call of the same / another species within the lag, against independent")
print("        Poisson processes with each species' mean rate during the busiest 16 hours of the day.")
busy = np.argsort(cnt)[-16:]
inb = np.isin(day, busy)
rate = np.bincount(k[inb], minlength=3) / (16 * 3600.0 * (t.max() - t.min()) / 86400.0)
nxt_same = np.full(len(t), np.inf); nxt_other = np.full(len(t), np.inf)
for j in range(3):
    tj = t[k == j]
    pos = np.searchsorted(tj, t, side="right")
    gap = np.where(pos < len(tj), tj[np.minimum(pos, len(tj) - 1)] - t, np.inf)
    nxt_same = np.where(k == j, gap, nxt_same)
    nxt_other = np.where(k != j, np.minimum(nxt_other, gap), nxt_other)
for lag in (2, 5, 10, 30, 60):
    os_, oo = float((nxt_same[inb] <= lag).mean()), float((nxt_other[inb] <= lag).mean())
    ps = float(np.mean([1.0 - np.exp(-rate[j] * lag) for j in k[inb]]))
    po = float(np.mean([1.0 - np.exp(-(rate.sum() - rate[j]) * lag) for j in k[inb]]))
    print(f"{lag:3d} s  same species  observed {os_:5.3f} |{'#' * int(round(os_ * 50)):<50}|")
    print(f"       same species  Poisson  {ps:5.3f} |{'.' * int(round(ps * 50)):<50}|")
    print(f"       other species observed {oo:5.3f} |{'#' * int(round(oo * 50)):<50}|")
    print(f"       other species Poisson  {po:5.3f} |{'.' * int(round(po * 50)):<50}|")
if len(sys.argv) > 6:
    tr = json.load(open(sys.argv[5])); est = json.load(open(sys.argv[6]))
    print("PLOT 4. Reference estimate (#) against the generator's value (|) for every scored quantity.")
    A, At = np.asarray(est["response_matrix"]), np.asarray(tr["response_matrix"])
    items = [(f"A[{i}][{j}]", A[i, j], At[i, j], 0.5) for i in range(3) for j in range(3)]
    items += [("spectral radius", float(max(abs(np.linalg.eigvals(A)))), tr["spectral_radius"], 1.0)]
    items += [(f"fraction {i}", est["response_fraction"][i], tr["response_fraction"][i], 1.0) for i in range(3)]
    items += [("Var x", est["salience_variance"][0], tr["salience_variance"][0], 2.5),
              ("Var y", est["salience_variance"][1], tr["salience_variance"][1], 2.5),
              ("corr(x, y)", est["salience_correlation"], tr["salience_correlation"], 1.0)]
    for name, e, v, top in items:
        lo = -1.0 if name.startswith("corr") else 0.0
        pe = int(round(50 * (e - lo) / (top - lo))); pv = int(round(50 * (v - lo) / (top - lo)))
        bar = ["#" if c < pe else " " for c in range(51)]
        bar[min(max(pv, 0), 50)] = "|"
        print(f"{name:16s} est {e:7.3f} true {v:7.3f} " + "".join(bar))
