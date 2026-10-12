"""Prototype v6: where along the line-width axis do the blind-trial models go wrong?
Fits each estimator once per simulated survey and reports its scatter quantiles on a grid of eta.

usage: python proto_v6.py <candidate> <rep> <spec,spec,...> <estimator,...> [n]
  estimator: a variant name (variants.py), quick4 or careful4 (the trial programs, imported).
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proto_v5 as P  # noqa: E402

GD, V = P.GD, P.V
E = V.E
GRID = (2.25, 2.3, 2.35, 2.45, 2.5, 2.55, 2.65, 2.7, 2.75)
TRIALS = HERE.parent / "blind_trials"
PROGRAMS = {"quick4": TRIALS / "quick_v4" / "estimate.py", "careful4": TRIALS / "careful_v4_partial" / "estimate.py"}


def load(label):
    spec = importlib.util.spec_from_file_location("trial_" + label, PROGRAMS[label])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["trial_" + label] = mod
    spec.loader.exec_module(mod)
    return mod


def fit(label, gal, meta, mods):
    if label == "quick4":
        m = mods.setdefault(label, load(label))
        out, best, _ = m.fit(gal, meta)
        sc = best.x[2:2 + m.NSC]
        return out["zero_point"], out["slope"], [[m.mix_quantile(sc, e, p) for p in (0.1, 0.9)] for e in GRID]
    if label == "careful4":
        m = mods.setdefault(label, load(label))
        mdl = m.TFModel(gal["cz"].to_numpy(float), gal["mag"].to_numpy(float), gal["mag_err"].to_numpy(float),
                        gal["logw"].to_numpy(float), gal["logw_err"].to_numpy(float), meta)
        th = mdl.fit()
        return float(th[0]), float(th[1]), [mdl.quantiles(th, e) for e in GRID]
    old, E.QUANTILE_ETAS = E.QUANTILE_ETAS, GRID
    try:
        a, b, q, _, _ = V.fit_variant(gal, meta, label)
    finally:
        E.QUANTILE_ETAS = old
    return a, b, q


def main():
    cand, rep, specs, ests = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4].split(",")
    GD.draw_eps = P.draw_eps
    mods = {}
    for spec in specs:
        S = {**GD.HIDDEN[spec], **P.CANDIDATES[cand]}
        if len(sys.argv) > 5:
            S["n"] = int(sys.argv[5])
        tq = np.array(P.truth_q(S, GRID))
        g = GD.simulate(S, seed=S["seed"] + 15485863 * (rep + 1))
        gal = pd.DataFrame({"cz": np.round(g["cz"], 1), "mag": np.round(g["mag"], 3), "mag_err": np.round(g["mag_err"], 3),
                            "logw": np.round(g["logw"], 4), "logw_err": np.round(g["logw_err"], 4)})
        meta = GD.survey_meta(S)
        cnt = [int(((gal["logw"] > e - 0.05) & (gal["logw"] <= e + 0.05)).sum()) for e in GRID]
        print(f"== {cand} {spec} rep {rep} n {len(gal)}  galaxies within 0.05 dex of each eta: {cnt}", flush=True)
        print("   eta      " + "  ".join(f"{e:>13}" for e in GRID), flush=True)
        print("   truth    " + "  ".join(f"{r[0]:+.2f}/{r[1]:+.2f}  " for r in tq), flush=True)
        for label in ests:
            t = time.time()
            try:
                a, b, q = fit(label, gal, meta, mods)
            except Exception as exc:
                print(f"   {label:9s} ERROR {exc!r}"[:200], flush=True)
                continue
            eq = np.array(q) - tq
            print(f"   {label:9s}" + "  ".join(f"{r[0]:+.3f}/{r[1]:+.3f}" for r in eq)
                  + f" | zp {a - S['a']:+.4f} slope {b - S['b']:+.3f} | {time.time() - t:.0f}s", flush=True)
            print(json.dumps(dict(cand=cand, spec=spec, rep=rep, n=len(gal), est=label, err_zp=a - S["a"], err_slope=b - S["b"],
                                  grid=GRID, err_q=eq.round(4).tolist())), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
