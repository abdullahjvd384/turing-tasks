"""Tolerance rule for task 393545 from the calibration fits and the profile-likelihood scans.

TOL = the smallest multiple of the grid (0.01 for gamma, 0.005 for delta) that is at least
  (a) 1.25 x the worst absolute error of the two correct estimators (reference and comparator) over every
      calibration fit, and at least
  (b) the identifiability need: the distance from the truth at which, on every hidden file and on both sides of the
      truth, the profile log-likelihood of the quantity is at least 3.0 units below the file's maximum. For gamma the
      profile is evaluated exactly at truth +- 0.10 and +- 0.15 (gamma held), and the need is the smallest of these
      offsets that meets the condition everywhere. For delta the exact profile points come from the Lagrangian
      scan, and the 3.0-unit distance on each side is read off a quadratic through the maximum and that side's
      points.

usage: python tolerances.py <dir with o_*.json, c_*.json and profile_scan.jsonl>
Writes calibration_runs.jsonl, calibration_table.txt and profile_table.txt into that directory.
"""
import glob
import json
import math
import os
import sys

import numpy as np

D = sys.argv[1]
GRID = {"gamma": 0.01, "delta": 0.005}


def load_cal():
    rows = []
    for f in sorted(glob.glob(os.path.join(D, "o_h*.json")) + glob.glob(os.path.join(D, "c_h*.json"))):
        lines = [l for l in open(f).read().splitlines() if l.startswith("{")]
        if not lines:
            continue
        d = json.loads(lines[-1])
        d.setdefault("method", "oracle")
        rows.append({k: d[k] for k in ("name", "seed", "method", "gamma", "delta", "err_g", "err_d", "sec") if k in d})
    return rows


def need_side(points, truth, sign):
    """points: (value, drop) with drop >= 0 (the maximum included). Distance from the truth on side `sign` where the
    quadratic through the maximum and that side's points reaches drop 3.0 (inf if it never does)."""
    best = min(points, key=lambda q: q[1])
    side = [q for q in points if sign * (q[0] - truth) > 0 and q is not best]
    if not side:
        return float("nan")
    if len(side) == 1:                                     # quadratic with its vertex at the maximum
        v1, d1 = side[0]
        if d1 <= 0:
            return float("inf")
        reach = best[0] + sign * abs(v1 - best[0]) * math.sqrt(3.0 / d1)
        return abs(reach - truth) if sign * (reach - truth) > 0 else 0.0
    v = np.array([best[0]] + [q[0] for q in side]); dr = np.array([best[1]] + [q[1] for q in side])
    a, b, c = np.polyfit(v, dr, 2)
    if a <= 0:
        return float("inf")
    disc = b * b - 4 * a * (c - 3.0)
    roots = [(-b + s * math.sqrt(disc)) / (2 * a) for s in (1, -1)] if disc >= 0 else []
    cand = [r for r in roots if sign * (r - best[0]) > 0]
    return abs(cand[0] - truth) if cand else float("inf")


def load_profiles():
    recs = [json.loads(l) for l in open(os.path.join(D, "profile_scan.jsonl"))]
    for f in sorted(glob.glob(os.path.join(D, "extra_*.json"))):           # extra exact points (gamma held)
        recs += [json.loads(l) for l in open(f).read().splitlines() if l.startswith("{")]
    out = {}
    for name in sorted({r["name"] for r in recs}):
        rs = [r for r in recs if r["name"] == name]
        fp = [r for r in rs if r.get("kind") == "fit_profile_points"]
        lls = [r["ll"] for r in rs if "ll" in r] + [l for r in fp for _, l in r["pts"]]
        lmax = max(lls)
        tr = next(r["truth"] for r in rs if "truth" in r)
        best = next(r for r in rs if r.get("kind") == "best")
        # only the maximum and fits with gamma held (each is a profile point); free fits that stopped early would
        # overstate the drop
        gp = [(best["gamma"], lmax - best["ll"])] + [(r["gamma"], lmax - r["ll"]) for r in rs if r.get("kind") == "gamma"]
        dp = [(best["delta"], lmax - best["ll"])] + [(r["delta"], lmax - r["ll"]) for r in rs if r.get("kind") == "lambda"]
        out[name] = dict(truth=tr, lmax=lmax, gamma=gp, delta=dp, recs=rs)
    return out


cal = load_cal()
prof = load_profiles()
with open(os.path.join(D, "calibration_runs.jsonl"), "w", newline="\n") as fh:
    for r in cal:
        fh.write(json.dumps(r) + "\n")
lines = ["Calibration fits (seed 0 = the shipped hidden file; other seeds re-simulate the same parameter set)", ""]
lines.append(f"{'file':9s} {'seed':>5s} {'method':10s} {'gamma err':>10s} {'delta err':>10s} {'seconds (1 thread)':>18s}")
for r in sorted(cal, key=lambda r: (r["name"], r["method"], r["seed"])):
    lines.append(f"{r['name']:9s} {r['seed']:5d} {r['method']:10s} {r['err_g']:+10.4f} {r['err_d']:+10.4f} {r.get('sec', 0):18.0f}")
worst = {"gamma": max([abs(r["err_g"]) for r in cal] or [0.0]), "delta": max([abs(r["err_d"]) for r in cal] or [0.0])}
lines += ["", f"fits: {len(cal)}; worst |error|: gamma {worst['gamma']:.4f}, delta {worst['delta']:.4f}"]
open(os.path.join(D, "calibration_table.txt"), "w", newline="\n").write("\n".join(lines) + "\n")

pl = ["Profile-likelihood scans: drop below each file's maximum log-likelihood", ""]
need = {"gamma": 0.0, "delta": 0.0}; where = {}
for name, p in prof.items():
    for q in ("gamma", "delta"):
        tv = p["truth"][q]
        pts = sorted(p[q])
        pl.append(f"{name} {q} (truth {tv:.4f}): " + ", ".join(f"{v:.4f}:{dr:.2f}" for v, dr in pts))
        for sgn in (-1, 1):
            if q == "gamma":                               # scan points at exact offsets from the truth
                ok = sorted(round(abs(v - tv), 6) for v, dr in pts if sgn * (v - tv) > 1e-9 and dr >= 3.0 and abs(v - tv) > 0.05)
                n = ok[0] if ok else float("inf")
            else:
                n = need_side(pts, tv, sgn)
            pl.append(f"    3.0-unit distance from the truth, {'lower' if sgn < 0 else 'upper'} side: {n:.4f}")
            if n > need[q]:
                need[q] = n; where[q] = (name, "lower" if sgn < 0 else "upper")
pl.append("")
tol = {}
for q in ("gamma", "delta"):
    a = 1.25 * worst[q]; b = need[q]
    tol[q] = math.ceil(max(a, b) / GRID[q] - 1e-9) * GRID[q] if math.isfinite(max(a, b)) else float("inf")
    pl.append(f"{q}: (a) 1.25 x worst = {a:.4f}; (b) identifiability need = {b:.4f} ({where.get(q)}); tolerance = {tol[q]:.3f}")
open(os.path.join(D, "profile_table.txt"), "w", newline="\n").write("\n".join(pl) + "\n")
print("\n".join(lines[-1:] + pl))
