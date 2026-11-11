"""Text plots of the synthetic data (the upload holds no images): one development dataset.

  1. calls per 15 min of the day (all labels, 24 days, local mean solar time): nothing in the dark, a morning peak
  2. peak frequency histogram (0.2-kHz bins): the low contact-call modes and the high band shared by high contact
     calls and seet calls (which calls are seet calls is not visible here)
  3. calls in the 15 min after every call above 6.8 kHz versus after every call below it (5-min bins): the freeze
     after seet calls shows as a dip after the high calls only
  4. lags from each call to the later calls within 0-120 s (5-s bins): the response bump above the background

usage: python synthetic_plots.py DATA_DIR OUT.txt
"""
import os
import sys

import numpy as np
import pandas as pd


def bar(v, vmax, width=44):
    return "#" * int(round(width * v / vmax)) if vmax > 0 else ""


def after_counts(t, idx, edges):
    out = np.zeros(len(edges) - 1)
    for k in idx:
        lo = np.searchsorted(t, t[k] + edges[0], side="right")
        hi = np.searchsorted(t, t[k] + edges[-1], side="right")
        out += np.histogram(t[lo:hi] - t[k], bins=edges)[0]
    return out / max(len(idx), 1)


def main(d, out):
    ev = pd.read_csv(os.path.join(d, "calls.csv"))
    t = ev.time.to_numpy(); x = ev.peak_khz.to_numpy()
    L = [f"Development dataset {os.path.basename(d.rstrip('/'))}: {len(t)} calls, 24 days", ""]
    L.append("1. Calls per 15 min of the day (all labels; local mean solar time; only bins with calls shown)")
    q = np.bincount(((t % 86400) // 900).astype(int), minlength=96)
    for k in range(96):
        if q[k]:
            L.append(f"  {k // 4:02d}:{15 * (k % 4):02d} {q[k]:6d} |{bar(q[k], q.max()):44s}|")
    L.append(f"  calls between 17:00 and 07:00: {int(q[:28].sum() + q[68:].sum())}")
    L.append("")
    L.append("2. Peak frequency (kHz), 0.2-kHz bins")
    h, e = np.histogram(x, bins=np.arange(1.4, 9.41, 0.2))
    for k in range(len(h)):
        L.append(f"  {e[k]:4.1f}-{e[k + 1]:4.1f} {h[k]:6d} |{bar(h[k], h.max()):44s}|")
    L.append("")
    L.append("3. Mean number of calls in 5-min bins after a call, for calls at or above 6.8 kHz vs below")
    edges = np.array([0.5, 300.5, 600.5, 900.5, 1200.5])
    hi = after_counts(t, np.nonzero(x >= 6.8)[0], edges)
    lo = after_counts(t, np.nonzero(x < 6.8)[0], edges)
    for k in range(len(hi)):
        L.append(f"  {int(edges[k]):4d}-{int(edges[k + 1]):4d} s  high {hi[k]:6.2f} |{bar(hi[k], max(hi.max(), lo.max()), 30):30s}|"
                 f"  low {lo[k]:6.2f} |{bar(lo[k], max(hi.max(), lo.max()), 30):30s}|")
    L.append("")
    L.append("4. Lags from each call to the later calls within 120 s (5-s bins, all calls)")
    lag = np.zeros(24)
    j = 0
    for k in range(len(t)):
        hi_k = np.searchsorted(t, t[k] + 120.0, side="right")
        lag += np.histogram(t[k + 1:hi_k] - t[k], bins=np.arange(0, 121, 5))[0]
    for k in range(24):
        L.append(f"  {5 * k:3d}-{5 * k + 5:3d} s {int(lag[k]):7d} |{bar(lag[k], lag.max()):44s}|")
    with open(out, "w", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L[:3]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
