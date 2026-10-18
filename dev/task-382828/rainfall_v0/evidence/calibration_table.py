"""Markdown calibration table for #382828 from calibration_runs.jsonl (one row per set, replicate and
method: xi, truth, err) at the tolerance in tests/test_state.py, plus the tolerance rule.
usage: python calibration_table.py [calibration_runs.jsonl]"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL = float(re.search(r"^TOL_XI = ([0-9.]+)", (HERE.parents[2] / "tasks/task-382828/tests/test_state.py").read_text(), re.M).group(1))
LABEL = {
    "oracle": "reference (prefix structure search, storm-type-coupled fast factor)",
    "ref_fine": "variant: one more point on the fast value grid",
    "ref_coarse": "variant: one point fewer on the fast value grid",
    "ref_full": "variant: structure search on the whole record",
    "gpd_all": "plain GPD fit to all depths",
    "pot90": "peaks over the 90% quantile",
    "pot99": "peaks over the 99% quantile",
    "pair_ratio": "scale-invariant likelihood of consecutive pairs",
    "kstate_bic": "K-state hidden Markov model with GPD emissions, K by BIC",
    "single_fast": "one fast factor (runs >= 3) + slow factors by BIC, no storm-type coupling",
    "indep2_geo": "two independent geometric-run factors, free 5-point laws (ignores the minimum run)",
    "indep2_sm": "two independent factors with runs >= 3, free 4-point laws",
    "indep3_sm": "fast + second free factor + two slow binaries, all independent (richer sieve)",
    "ar2": "two latent Gaussian AR(1) log-scale components",
}


def main(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    sets = sorted({r["set"] for r in rows})
    methods = [m for m in LABEL if any(r["method"] == m for r in rows)]
    ref = [r for r in rows if r["method"] == "oracle"]
    worst = max(abs(r["err"]) for r in ref)
    rule = 0.005 * math.ceil(round(1.25 * worst / 0.005, 9))
    print(f"Tolerance {TOL:.3f}. Rule: the smallest multiple of 0.005 that is at least 1.25 x the reference's worst "
          f"absolute error over its {len(ref)} calibration fits: 1.25 x {worst:.4f} = {1.25 * worst:.4f} -> {rule:.3f}"
          + ("" if abs(rule - TOL) < 1e-9 else f"   ** MISMATCH with TOL_XI = {TOL} **") + "\n")
    print("| Estimator | Fits | Mean error | Worst error | Records passed | All six passed, same replicate |")
    print("|---|---|---|---|---|---|")
    for m in methods:
        rr = [r for r in rows if r["method"] == m]
        e = np.array([r["err"] for r in rr])
        reps = sorted({r["rep"] for r in rr})
        joint = [all(abs(r["err"]) <= TOL for r in rr if r["rep"] == rep)
                 and len([r for r in rr if r["rep"] == rep]) == len(sets) for rep in reps]
        print(f"| {LABEL[m]} | {len(e)} | {e.mean():+.4f} | {e[np.argmax(np.abs(e))]:+.4f} | {(np.abs(e) <= TOL).mean():.0%} | "
              f"**{np.mean(joint):.0%}** ({sum(joint)}/{len(joint)}) |")
    print("\nPer set (mean error / worst error / pass rate (fits)):")
    for m in methods:
        parts = []
        for s in sets:
            e = np.array([r["err"] for r in rows if r["method"] == m and r["set"] == s])
            if e.size:
                parts.append(f"{s}: {e.mean():+.3f} / {e[np.argmax(np.abs(e))]:+.3f} / {(np.abs(e) <= TOL).mean():.0%} ({e.size})")
        print(f"- {m}: " + "; ".join(parts))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "calibration_runs.jsonl")
