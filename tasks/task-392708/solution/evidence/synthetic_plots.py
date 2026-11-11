"""Text plots of the synthetic data of #392708 (the upload holds no images): one development dataset, and the
reference's estimate of it against its truth.

  1. trade values: histogram of log10(value)
  2. lags from each trade to the later trades within 10 s, 0.25-s bins: the burst pile inside 2 s
  3. excess activity after a trade by value decile: trades 2-120 s later minus trades 2-120 s earlier,
     for isolated trades (no other trade within 2 s on either side: mostly single-trade decisions) and for
     clustered trades (another trade within 2 s before: mostly later trades of bursts). Isolated trades show the
     concave rise with value; clustered trades of the same value evoke less, because their marginal impact is
     smaller (their decision's earlier trades already moved the price) - the latent aggregation the record hides
  4. trades per 30 minutes on instrument 0 over day 20: the activity level on top of the daily shape
  5. reference estimate against the truth (if given)

usage: python synthetic_plots.py DATA_DIR OUT.txt [TRUTH.json REFERENCE.json]
"""
import json
import os
import sys

import numpy as np
import pandas as pd


def bar(v, vmax, width=36):
    return "#" * int(round(width * max(v, 0.0) / vmax)) if vmax > 0 else ""


def main(d, out, truth=None, ref=None):
    ev = pd.read_csv(os.path.join(d, "trades.csv"))
    t = ev["time"].to_numpy(float)
    c = ev["instrument"].to_numpy(int)
    v = ev["value"].to_numpy(float)
    name = os.path.basename(os.path.normpath(d))
    L = [f"Development {name}: {len(t)} trades in 30 days (instruments 0/1/2: {np.bincount(c, minlength=3).tolist()})",
         ""]
    L.append("1. Trade values (thousand USDT), histogram of log10(value)")
    lv = np.log10(v)
    edges = np.arange(np.floor(lv.min() * 4) / 4, lv.max() + 0.25, 0.25)
    h = np.histogram(lv, edges)[0]
    for a, b, k in zip(edges[:-1], edges[1:], h):
        L.append(f"  {10 ** a:9.4f}-{10 ** b:9.4f} {k:6d} |{bar(k, h.max()):36s}|")
    q = np.quantile(v, [0.01, 0.5, 0.99, 0.999])
    L.append(f"  quantiles 1 / 50 / 99 / 99.9 %: {q[0]:.4f} / {q[1]:.3f} / {q[2]:.2f} / {q[3]:.2f}")
    hi = np.searchsorted(t, t + 10.0, side="right")
    lags = np.concatenate([t[k + 1:hi[k]] - t[k] for k in range(len(t))])
    L += ["", "2. Lags from each trade to later trades within 10 s, pairs per 0.25-s bin (bursts: 0.01-2 s)"]
    e2 = np.arange(0.0, 10.01, 0.25)
    h2 = np.histogram(lags, e2)[0]
    for a, b, k in zip(e2[:-1], e2[1:], h2):
        L.append(f"  {a:5.2f}-{b:5.2f} s {k:6d} |{bar(k, h2.max()):36s}|")
    before = np.r_[np.inf, np.diff(t)]
    after = np.r_[np.diff(t), np.inf]
    iso = (before > 2.0) & (after > 2.0)
    clu = before <= 2.0
    lo = np.searchsorted(t, t + 2.0, side="right")
    up = np.searchsorted(t, t + 120.0, side="right")
    pre_hi = np.searchsorted(t, t - 2.0, side="left")
    pre_lo = np.searchsorted(t, t - 120.0, side="left")
    follow = (up - lo).astype(float) - (pre_hi - pre_lo).astype(float)
    base = 0.0
    L += ["", "3. Excess activity after a trade by value decile of the trade: trades 2-120 s after it minus trades",
          "   2-120 s before it (the before-window cancels the activity level locally)",
          f"   (isolated: {iso.sum()} trades; clustered: {clu.sum()} trades)"]
    dec = np.quantile(v, np.linspace(0, 1, 11))
    rows = []
    for k in range(10):
        m = (v >= dec[k]) & (v <= dec[k + 1])
        rows.append((dec[k], dec[k + 1], follow[m & iso].mean() - base, follow[m & clu].mean() - base))
    vmax = max(max(abs(r[2]), abs(r[3])) for r in rows)
    for a, b, x, y in rows:
        L.append(f"  {a:8.4f}-{b:8.3f}  isolated {x:+.3f} |{bar(x, vmax, 18):18s}|  clustered {y:+.3f} "
                 f"|{bar(y, vmax, 18):18s}|")
    L += ["", "4. Instrument 0, trades per 30 minutes on day 20"]
    day = (t >= 19 * 86400) & (t < 20 * 86400) & (c == 0)
    m = np.bincount(((t[day] - 19 * 86400) // 1800).astype(int), minlength=48)
    for k in range(0, 48, 4):
        L.append("  " + "  ".join(f"{(k + j) // 2:02d}:{((k + j) % 2) * 30:02d} {m[k + j]:3d} "
                                  f"|{bar(m[k + j], m.max(), 10):10s}|" for j in range(4)))
    if truth and ref:
        tr = json.load(open(truth))
        rf = json.load(open(ref))
        rf = rf.get("estimate", rf)
        L += ["", "5. Reference estimate (solution/estimate.py) against the truth of this dataset",
              f"   impact exponent: truth {tr['impact_exponent']:.3f}, reference {rf['impact_exponent']:.3f}",
              "   reaction matrix B, truth | reference:"]
        for i in range(3):
            L.append("     " + " ".join(f"{x:6.3f}" for x in tr["reaction_matrix"][i]) + "   |  "
                     + " ".join(f"{x:6.3f}" for x in rf["reaction_matrix"][i]))
        L.append("   endogenous fraction, truth: " + " ".join(f"{x:.3f}" for x in tr["endogenous_fraction"])
                 + " | reference: " + " ".join(f"{x:.3f}" for x in rf["endogenous_fraction"]))
    open(out, "w", newline="\n", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])
