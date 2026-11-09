"""Physical-premise facts of generated datasets (for the premise table and the README).

usage: python premise_facts.py OUT.txt DIR [DIR ...]   (each DIR holds calls.csv, census.csv, record.csv, truth.json)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

LAT, SUP = 1.5, 120.0


def lomax_tail(x, c, g):
    return (1 + x / c) ** (-g) - (1 + SUP / c) ** (-g)


def facts(d):
    tr = json.load(open(os.path.join(d, "truth.json")))
    ev = pd.read_csv(os.path.join(d, "calls.csv"))
    rec = pd.read_csv(os.path.join(d, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    days = (t1 - t0) / 86400.0
    cen = np.asarray(tr["census"]); hour = (ev["time"].to_numpy() % 86400.0) / 3600.0; sp = ev["species"].to_numpy()
    per_day = np.bincount(sp, minlength=3) / cen / days
    dawn = (hour >= 4.5) & (hour < 6.5)
    dawn_min = np.bincount(sp[dawn], minlength=3) / cen / (days * 120.0)
    night = float(((hour >= 22) | (hour < 3)).mean()); morn = float(((hour >= 4) & (hour < 8)).mean())
    Ag = np.asarray(tr["generating_matrix"]); M = cen[:, None] - np.eye(3, dtype=int)
    q = np.where(M > 0, Ag / np.maximum(M, 1), np.nan)
    cons = [round(float(q[i, i]), 3) for i in range(3) if M[i, i] > 0]
    het = [float(q[i, j]) for i in range(3) for j in range(3) if i != j and M[i, j] > 0]
    ratio = [float(q[i, j] / q[j, j]) for i in range(3) for j in range(3) if i != j and M[j, j] > 0 and q[j, j] > 0]
    c, g = tr["kernel"]["c"], tr["kernel"]["gamma"]
    med, p10, p60 = [], [], []
    for cj, gj in zip(c, g):
        z = 1 - (1 + SUP / cj) ** (-gj)
        u = 0.5 * z; med.append(LAT + cj * ((1 - u) ** (-1 / gj) - 1))
        p10.append(lomax_tail(10 - LAT, cj, gj) / z); p60.append(lomax_tail(60 - LAT, cj, gj) / z)
    R = np.asarray(tr["response_matrix"])
    # single-male species: inter-song gaps of one male; runs of equal gaps (to the ms); peak rates incl. answers
    ex_share, ex_mode, peak10, peak60, mingap = [], [], [], [], []
    for s_ in range(3):
        ts = np.sort(ev["time"].to_numpy()[sp == s_])
        g_ = np.round(np.diff(ts), 3)
        if cen[s_] == 1:
            vals, cnt = np.unique(g_, return_counts=True)
            ex_mode.append(float(cnt.max() / len(g_))); mingap.append(float(g_.min()))
        if cen[s_] == 1:                        # lone males only: per-male peaks are exact
            c10 = np.searchsorted(ts, ts + 600.0) - np.arange(len(ts))
            c60 = np.searchsorted(ts, ts + 60.0) - np.arange(len(ts))
            peak10.append(c10.max() / 10.0); peak60.append(c60.max())
    delayed = (tr["delayed_spontaneous"] + tr["delayed_answers"]) / tr["n_calls"]
    return (f"{os.path.basename(d.rstrip('/'))} songs {tr['n_calls']} census {list(cen)} songs/male/day "
            f"{per_day.min():.0f}-{per_day.max():.0f} dawn(04:30-06:30) songs/min/male {dawn_min.min():.1f}-{dawn_min.max():.1f} "
            f"night(22-03h) {night:.3f} dawn(04-08h) {morn:.2f} delayed {delayed:.3f} "
            f"q_cons {cons} q_het {min(het):.3f}-{max(het):.3f} het/cons max {max(ratio) if ratio else float('nan'):.2f} "
            f"pmax {tr['answer_probability_max']:.2f} delay median {min(med):.1f}-{max(med):.1f}s >10s {min(p10):.2f}-{max(p10):.2f} "
            f">60s {min(p60):.3f}-{max(p60):.3f} realised colsum {R.sum(0).min():.2f}-{R.sum(0).max():.2f} "
            f"rho {tr['spectral_radius']:.3f} (generating {tr['generating_spectral_radius']:.3f}) "
            f"f {min(tr['response_fraction']):.2f}-{max(tr['response_fraction']):.2f} V {tr['salience_variance']:.2f} "
            f"shape max/min half-hour {max(tr['shape_max_ratio_half_hour']):.2f} merged {(tr.get('merged_spontaneous', 0) + tr.get('merged_answers', 0)) / max(tr['n_calls'] + tr.get('merged_spontaneous', 0) + tr.get('merged_answers', 0), 1):.4f} "
            f"lone-male most common gap share {max(ex_mode) if ex_mode else float('nan'):.4f} min gap {min(mingap) if mingap else float('nan'):.3f} "
            f"lone-male peak 10-min songs/min {max(peak10) if peak10 else float('nan'):.1f} peak 60-s songs {max(peak60) if peak60 else float('nan'):.0f}")


if __name__ == "__main__":
    lines = [facts(d) for d in sys.argv[2:]]
    open(sys.argv[1], "w", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))
