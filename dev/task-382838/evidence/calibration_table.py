"""Markdown calibration table for #382838 (v2: washdown timing, six-day position profile) from
calibration_runs.jsonl, at the tolerances in tests/test_state.py, and the tolerance rule.
usage: python calibration_table.py > calibration_table.md"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TM, TQ = 0.30, 0.50
D_MEDIAN = 0.30             # smallest median tolerance meeting (d) (profile_quantiles.txt): 0.25 fails on hidden_5
D_NOTE = ("(d) binds the median: at 0.25 the point truth + 0.25 on hidden_5 is only 2.16 units worse than the best fit, "
          "while at 0.30 / 0.50 every boundary point on every file is at least 3.70 units worse (profile_quantiles.txt).")
IDENT_GAP = (0.188, 0.395)   # identifiability worst case over the hidden files' washdown windows (logs/identifiability.log)
LABEL = {
    "oracle": "reference (washdown-time exposure, free six-day intake and dispatch profile, lognormal-mixture sieve)",
    "hist_density": "structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC choice between no profile and the full six-day profile",
}
rows = [json.loads(l) for l in (HERE / "calibration_runs.jsonl").read_text().splitlines()]
rows = [r for r in rows if r["spec"].startswith("hidden_")]


def table(keys):
    out = []
    for k in keys:
        rs = [r for r in rows if k in r["est"]]
        reps = sorted({r["rep"] for r in rs})
        dm = np.array([r["est"][k][0] - r["truth"]["median"] for r in rs])
        dq = np.array([r["est"][k][1] - r["truth"]["q95"] for r in rs])
        ok = (np.abs(dm) <= TM) & (np.abs(dq) <= TQ)
        joint = [all(abs(r["est"][k][0] - r["truth"]["median"]) <= TM and abs(r["est"][k][1] - r["truth"]["q95"]) <= TQ
                     for r in rs if r["rep"] == rep) for rep in reps]
        out.append(f"| {LABEL[k]} | {len(dm)} | {dm[np.argmax(np.abs(dm))]:+.2f} | {dq[np.argmax(np.abs(dq))]:+.2f} | "
                   f"{ok.mean():.0%} | **{np.mean(joint):.0%}** ({sum(joint)}/{len(joint)}) |")
    return out


worst = lambda k, j, key: max(abs(r["est"][k][j] - r["truth"][key]) for r in rows if k in r["est"])
n_ref = sum("oracle" in r["est"] for r in rows)
n_ind = sum("hist_density" in r["est"] for r in rows)
ref_m, ref_q = worst("oracle", 0, "median"), worst("oracle", 1, "q95")
ind_m, ind_q = worst("hist_density", 0, "median"), worst("hist_density", 1, "q95")
rule = lambda *w: 0.05 * math.ceil(round(1.2 * max(w) / 0.05, 9))
assert abs(max(rule(ref_m, ind_m, IDENT_GAP[0]), D_MEDIAN) - TM) < 1e-9, (rule(ref_m, ind_m, IDENT_GAP[0]), D_MEDIAN)
assert abs(rule(ref_q, ind_q, IDENT_GAP[1]) - TQ) < 1e-9, rule(ref_q, ind_q, IDENT_GAP[1])
print(f"Tolerances {TM:.2f} (median) / {TQ:.2f} (q95) days. Rule: each tolerance is the smallest multiple of 0.05 "
      f"that is at least 1.2 x the largest of (a) the reference's worst absolute error over its {n_ref} calibration "
      f"fits, (b) the structurally independent method's worst absolute error over its {n_ind} fits and (c) the "
      f"largest quantile gap the stated model leaves unidentified, and (d) on every hidden file the profile likelihood of each quantile at truth +- tolerance is at least 3.0 units below the best fit. Median: 1.2 x max({ref_m:.3f}, {ind_m:.3f}, "
      f"{IDENT_GAP[0]:.3f}) = {1.2 * max(ref_m, ind_m, IDENT_GAP[0]):.3f} -> {rule(ref_m, ind_m, IDENT_GAP[0]):.2f} by (a)-(c), raised to {TM:.2f} by (d); 95th percentile: "
      f"1.2 x max({ref_q:.3f}, {ind_q:.3f}, {IDENT_GAP[1]:.3f}) = {1.2 * max(ref_q, ind_q, IDENT_GAP[1]):.3f} "
      f"-> {TQ:.2f}. " + D_NOTE + "\n")
print("| Estimator | Fits | Worst median error | Worst q95 error | Report files passed | All six passed, same replicate |")
print("|---|---|---|---|---|---|")
print("\n".join(table(["oracle", "hist_density"])))
