"""Text plots of the synthetic development data, from the data files alone (no fitting).
usage: python synthetic_plots.py <dataset_dir> <events file> <label column> <window start s> <bin s> <number of bins>"""
import csv
import sys

import numpy as np

d, name, col = sys.argv[1], sys.argv[2], sys.argv[3]
t0, width, nb = float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
rows = list(csv.DictReader(open(f"{d}/{name}")))
t = np.array([float(r["time"]) for r in rows])
k = np.array([int(r[col]) for r in rows])
edges = t0 + width * np.arange(nb + 1)
H = np.array([np.histogram(t[k == j], edges)[0] for j in range(3)])
print("PLOT 1. Recorded events per bin, one column per type or species (0, 1, 2), then all three as a bar.")
for b in range(nb):
    print(f"{(edges[b] - t0) / 3600:5.2f} h |{H[0, b]:3d} {H[1, b]:3d} {H[2, b]:3d} | " + "#" * int(H[:, b].sum()))
gaps = np.diff(t)
gaps = gaps[gaps < 3600.0]            # not across an idle period between windows
rate = 1.0 / gaps.mean()
print("PLOT 2. Share of events followed by another event within the lag, against a Poisson process of the same mean rate.")
for lag in (1, 3, 10, 30, 100, 300, 600):
    o = float((gaps <= lag).mean())
    p = 1.0 - float(np.exp(-rate * lag))
    print(f"{lag:4d} s  observed {o:5.3f} |{'#' * int(round(o * 50)):<50}|")
    print(f"        Poisson  {p:5.3f} |{'.' * int(round(p * 50)):<50}|")
