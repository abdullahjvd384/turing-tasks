"""Text plots of the synthetic data of #404510 (the upload holds no images).

usage: python synthetic_plots.py <dataset dir with catalog.csv> [diagnostics.json ground_truth.json]
  1. around the largest event of the catalog: recorded events per interval and the smallest recorded magnitude
     (the moving completeness edge of short-term aftershock incompleteness);
  2. Gutenberg-Richter counts of the recorded magnitudes overall and within one day after every M >= 5.5 event;
  3. with a verifier diagnostics.json: the reference against the truth on every hidden set.
"""
import json
import math
import sys

import numpy as np


def bar(v, vmax, width=40, ch="#"):
    return ch * int(round(width * v / vmax)) if vmax > 0 else ""


def main():
    d = np.genfromtxt(sys.argv[1] + "/catalog.csv", delimiter=",", names=True)
    t, M = d["time"], d["magnitude"]
    k = int(np.argmax(M))
    t0, M0 = t[k], M[k]
    print("1. Around the largest event (M %.2f at day %.3f): recorded events and smallest recorded magnitude" % (M0, t0))
    edges = [(-1.0, 0.0)] + [(10 ** a, 10 ** (a + 0.5)) for a in np.arange(-4.0, 1.01, 0.5)]
    rows = []
    for a, b in edges:
        if a < 0:
            sel = (t >= t0 + a) & (t < t0)
            lab = "1 day before"
        else:
            sel = (t > t0 + a) & (t <= t0 + b)
            lab = "%8.4f-%-8.4f d" % (a, b)
        n = int(sel.sum())
        rate = n / ((b - a) if a >= 0 else 1.0)
        mmin = float(M[sel].min()) if n else float("nan")
        rows.append((lab, n, rate, mmin))
    rmax = max(math.log10(r + 1) for _, _, r, _ in rows)
    for lab, n, rate, mmin in rows:
        print("  %-20s n=%5d  rate/day %9.1f |%-40s| min M %s" % (lab, n, rate, bar(math.log10(rate + 1), rmax),
                                                                   "%.2f" % mmin if n else "  - "))
    print("  (bars: log10 of the rate; the smallest recorded magnitude falls as the masking threshold decays)")
    print()
    print("2. Recorded magnitudes per 0.5 unit: whole catalog vs within 1 day after an M >= 5.5 event")
    big = t[M >= 5.5]
    after = np.zeros(t.size, bool)
    for tb in big:
        after |= (t > tb) & (t <= tb + 1.0)
    bins = np.arange(2.0, 7.01, 0.5)
    h_all, _ = np.histogram(M, bins)
    h_aft, _ = np.histogram(M[after], bins)
    for i in range(bins.size - 1):
        print("  M %.1f-%.1f  all %6d |%-30s|  after %5d |%-30s|" % (
            bins[i], bins[i + 1], h_all[i], bar(math.log10(h_all[i] + 1), math.log10(h_all.max() + 1), 30),
            h_aft[i], bar(math.log10(h_aft[i] + 1), math.log10(max(h_aft.max(), 1) + 1), 30, "*")))
    print("  (log scale; the whole catalog follows Gutenberg-Richter; after large events the smallest magnitudes")
    print("   are missing: those events occurred but were masked, and they still triggered)")
    if len(sys.argv) > 2:
        print()
        print("3. Reference against truth on the hidden sets (verifier diagnostics.json)")
        dg = json.load(open(sys.argv[2]))
        gt = json.load(open(sys.argv[3]))
        print("  | set | alpha est / true | b est / true | triggered fraction est / true | missed est / true | hidden-parent share est / true |")
        for name in sorted(dg):
            r = dg[name]
            e, tr = r.get("output", {}), gt[name]
            if not isinstance(e, dict) or r.get("contract") != "ok":
                continue
            e = {k: float(v) for k, v in e.items()}
            print("  | %s | %.3f / %.2f | %.3f / %.2f | %.3f / %.3f | %.0f / %d | %.4f / %.4f |" % (
                name, e["alpha"], tr["alpha"], e["b_value"], tr["b_value"], e["triggered_fraction"],
                tr["triggered_fraction"], e["missed_events"], tr["missed_events"], e["hidden_parent_fraction"],
                tr["hidden_parent_fraction"]))


if __name__ == "__main__":
    main()
