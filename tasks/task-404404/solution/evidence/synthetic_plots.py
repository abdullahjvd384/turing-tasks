"""Text plots of the synthetic data (the upload holds no images): development dataset 1.

  1. songs per hour of the day (all 6 days, all species): dawn peak, daytime plateau, dusk bump, night floor
  2. intervals between consecutive songs of a species with one male: none below 2 s (busy period), smooth above
  3. lags from each song to the later songs of the OTHER species within 0-20 s: nothing in the first 1.5 s
     beyond the background level, then the answer bump of the delay law

usage: python synthetic_plots.py DATA_DIR OUT.txt
"""
import os
import sys

import numpy as np
import pandas as pd


def bar(v, vmax, width=40):
    return "#" * int(round(width * v / vmax)) if vmax > 0 else ""


def main(d, out):
    ev = pd.read_csv(os.path.join(d, "calls.csv"))
    cen = pd.read_csv(os.path.join(d, "census.csv")).sort_values("species")["individuals"].to_numpy()
    t = ev["time"].to_numpy(); sp = ev["species"].to_numpy()
    L = [f"Development dataset {os.path.basename(d.rstrip('/'))}: {len(t)} songs, census {list(cen)}", ""]
    L.append("1. Songs per hour of the day (all species, 6 days; local mean solar time)")
    h = np.bincount(((t % 86400) // 3600).astype(int), minlength=24)
    for k in range(24):
        L.append(f"  {k:02d}h {h[k]:6d} |{bar(h[k], h.max()):40s}|")
    lone = [s for s in range(3) if cen[s] == 1]
    s = lone[0]
    g = np.diff(np.sort(t[sp == s]))
    L += ["", f"2. Intervals between consecutive songs of species {s} (one male), 0.25-s bins from 1 s to 6 s"]
    edges = np.arange(1.0, 6.01, 0.25); c = np.histogram(g, edges)[0]
    for a, b, v in zip(edges[:-1], edges[1:], c):
        L.append(f"  {a:4.2f}-{b:4.2f} s {v:6d} |{bar(v, c.max()):40s}|")
    L.append(f"  shortest interval {g.min():.3f} s; most common millisecond value holds "
             f"{np.unique(np.round(g, 3), return_counts=True)[1].max() / len(g):.4%} of the intervals")
    L += ["", "3. Lags from each song to later songs of the other species, 0.5-s bins, 0-20 s (answers start 1.5 s after",
          "   the answered song; below 1.5 s only chance coincidences)"]
    lags = []
    o = np.argsort(t); t2, s2 = t[o], sp[o]
    hi = np.searchsorted(t2, t2 + 20.0)
    for k in range(len(t2)):
        seg = slice(k + 1, hi[k])
        lags.append((t2[seg] - t2[k])[s2[seg] != s2[k]])
    lags = np.concatenate(lags)
    edges = np.arange(0.0, 20.01, 0.5); c = np.histogram(lags, edges)[0]
    for a, b, v in zip(edges[:-1], edges[1:], c):
        L.append(f"  {a:4.1f}-{b:4.1f} s {v:6d} |{bar(v, c.max()):40s}|")
    open(out, "w", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
