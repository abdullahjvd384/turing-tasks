"""Summarise proto_v5/proto_v7 logs: per estimator, the mean, SD and worst error of the zero-point,
the slope and each graded quantile, and the tolerances the rule would give per line width.

usage: python protosum.py <log> [<log> ...] [--ref reference --pos mix_alt5 --cand isl]
"""
import argparse
import collections
import json
import math

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("logs", nargs="+")
ap.add_argument("--ref", default="reference")
ap.add_argument("--pos", default="mix_alt5")
ap.add_argument("--cand", default=None)
args = ap.parse_args()

rows = collections.defaultdict(list)
for f in args.logs:
    for line in open(f, encoding="utf-8"):
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if "err_q" not in r or (args.cand and r.get("cand", r.get("shape")) != args.cand):
            continue
        rows[r["est"]].append(r)


def up(x, g):
    return math.ceil(round(x / g, 6)) * g


etas = (2.35, 2.55, 2.75)
for est, R in rows.items():
    Q = np.array([r["err_q"] for r in R]); zp = np.array([r["err_zp"] for r in R]); sl = np.array([r["err_slope"] for r in R])
    print(f"{est}: n={len(R)}  zp mean {zp.mean():+.4f} sd {zp.std():.4f} worst {np.abs(zp).max():.4f} | "
          f"slope mean {sl.mean():+.3f} sd {sl.std():.3f} worst {np.abs(sl).max():.3f}")
    for i, e in enumerate(etas):
        print(f"   eta {e}: q10 mean {Q[:, i, 0].mean():+.3f} sd {Q[:, i, 0].std():.3f} worst {np.abs(Q[:, i, 0]).max():.3f}"
              f" | q90 mean {Q[:, i, 1].mean():+.3f} sd {Q[:, i, 1].std():.3f} worst {np.abs(Q[:, i, 1]).max():.3f}")

if args.ref in rows and args.pos in rows:
    R, P = rows[args.ref], rows[args.pos]
    def worst(S, f):
        return max(f(r) for r in S)
    tol = {}
    tol["zp"] = up(max(1.25 * worst(R, lambda r: abs(r["err_zp"])), worst(P, lambda r: abs(r["err_zp"]))), 0.005)
    tol["slope"] = up(max(1.25 * worst(R, lambda r: abs(r["err_slope"])), worst(P, lambda r: abs(r["err_slope"]))), 0.01)
    for i, e in enumerate(etas):
        tol[e] = up(max(1.25 * worst(R, lambda r: max(map(abs, r["err_q"][i]))), worst(P, lambda r: max(map(abs, r["err_q"][i])))), 0.005)
    tol["q_all"] = up(max(1.25 * worst(R, lambda r: r["max_err_q"]), worst(P, lambda r: r["max_err_q"])), 0.005)
    print("rule tolerances:", tol)
    for est, S in rows.items():
        def ok(r, per_eta):
            if abs(r["err_zp"]) > tol["zp"] or abs(r["err_slope"]) > tol["slope"]:
                return False
            if per_eta:
                return all(max(map(abs, r["err_q"][i])) <= tol[e] for i, e in enumerate(etas))
            return r["max_err_q"] <= tol["q_all"]
        by_rep = collections.defaultdict(list)
        for r in S:
            by_rep[r["rep"]].append(r)
        print(f"  {est}: surveys passed per-eta {sum(ok(r, True) for r in S)}/{len(S)}, single-q {sum(ok(r, False) for r in S)}/{len(S)};"
              f" replicates with all surveys passed per-eta {sum(all(ok(r, True) for r in v) for v in by_rep.values())}/{len(by_rep)}")
