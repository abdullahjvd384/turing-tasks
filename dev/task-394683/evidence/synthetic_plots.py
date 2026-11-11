"""Text plots of the synthetic data (the upload holds no images): one development dataset.

  1. trades per hour of the day (all 60 days, all instruments): the time-of-day shape
  2. lags from each trade to the later trades within 600 s, same instrument vs other instruments, in 10-s bins
     and their ratio S/X: bursts fill the first 2 s; evocations (one delay density for every pair) and the activity
     level give the smooth decay and the floor of both curves; S exceeds X at every lag because the decision-level
     matrix B of this set has a larger diagonal; split orders add same-instrument pairs only, one gap (30-300 s)
     or more (up to 12 decisions) after the earlier decision: the hump of S/X inside 30-300 s
  3. trades per 30 minutes on instrument 0 over one day: the activity level's jumps on top of the daily shape

usage: python synthetic_plots.py DATA_DIR OUT.txt
"""
import os
import sys

import numpy as np
import pandas as pd


def bar(v, vmax, width=36):
    return "#" * int(round(width * v / vmax)) if vmax > 0 else ""


def main(d, out):
    ev = pd.read_csv(os.path.join(d, "trades.csv"))
    t = ev["time"].to_numpy(float); c = ev["instrument"].to_numpy(int)
    name = os.path.basename(os.path.normpath(d))
    L = [f"Development {name}: {len(t)} trades in 60 days (instruments 0/1/2: {np.bincount(c, minlength=3).tolist()})", ""]
    L.append("1. Trades per hour of the day (all instruments, 60 days)")
    h = np.bincount(((t % 86400) // 3600).astype(int), minlength=24)
    for k in range(24):
        L.append(f"  {k:02d}h {h[k]:6d} |{bar(h[k], h.max()):36s}|")
    # all ordered pairs (earlier, later) within 600 s
    same, cross = [], []
    hi = np.searchsorted(t, t + 600.0, side="right")
    for k in range(len(t)):
        seg = slice(k + 1, hi[k])
        lag = t[seg] - t[k]; sm = c[seg] == c[k]
        same.append(lag[sm]); cross.append(lag[~sm])
    same = np.concatenate(same); cross = np.concatenate(cross)
    # cross pairs are summed over two other instruments: divide by 2 so both curves count pairs per instrument pair
    L += ["", "2. Lags from each trade to later trades within 600 s, pairs per 10-s bin: same instrument (S) and other",
          "   instrument (X, per instrument pair, i.e. halved), and S/X. The S/X hump inside 30-300 s (dashed) is the",
          "   split-order continuations; outside it S/X is the evocation ratio (larger diagonal of B) plus later",
          "   continuations two or more gaps on.",
          f"   0-2 s: S {np.sum(same <= 2.0)}, X {np.sum(cross <= 2.0) / 2:.0f} (bursts); 2-10 s: S {np.sum((same > 2) & (same <= 10))}, "
          f"X {np.sum((cross > 2) & (cross <= 10)) / 2:.0f}"]
    edges = np.arange(10.0, 600.01, 10.0)
    cs = np.histogram(same, edges)[0].astype(float); cx = np.histogram(cross, edges)[0] / 2.0
    vmax = max(cs.max(), cx.max())
    for a, b, s_, x_ in zip(edges[:-1], edges[1:], cs, cx):
        if (a >= 300 and int(a) % 50) or (100 <= a < 300 and int(a) % 20):
            continue                                         # coarser above 100 s
        mark = "-" if 30 <= a < 300 else " "
        L.append(f"  {a:4.0f}-{b:3.0f} s {mark} S {s_:6.0f} |{bar(s_, vmax, 22):22s}|  X {x_:6.0f} |{bar(x_, vmax, 22):22s}|"
                 f"  S/X {s_ / x_:4.2f} {bar(s_ / x_ - 1.0, 1.5, 15)}")
    L += ["", "3. Instrument 0, trades per 30 minutes on day 20 (the daily shape alone would give a smooth curve)"]
    day = (t >= 19 * 86400) & (t < 20 * 86400) & (c == 0)
    m = np.bincount(((t[day] - 19 * 86400) // 1800).astype(int), minlength=48)
    for k in range(0, 48, 4):
        L.append("  " + "  ".join(f"{(k + j) // 2:02d}:{((k + j) % 2) * 30:02d} {m[k + j]:3d} |{bar(m[k + j], m.max(), 10):10s}|"
                                  for j in range(4)))
    open(out, "w", newline="\n", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
