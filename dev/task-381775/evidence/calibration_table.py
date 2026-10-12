"""Markdown calibration table for #381775 from calibration_runs.jsonl at the tolerances in
tests/test_state.py, with the tolerance rule checked against those constants.

usage: python calibration_table.py            (prints the table; exits non-zero if the rule and TOL disagree)
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEST = HERE.parents[2] / "tasks" / "task-381775" / "tests" / "test_state.py"
TOL = eval(re.search(r"^TOL = (\{[^}]*\})", TEST.read_text(encoding="utf-8"), re.M).group(1))
TM, TE = TOL["site_mean"], TOL["exceed_frac"]
STEP, FACTOR = 0.005, 1.25
LABEL = {
    "reference": "reference (sparse SPDE joint model, 0.1 km grid, sub-grid offset, corrected posterior means)",
    "spde_nosb": "reference model without the sub-grid size-bias offset",
    "spde_mode": "reference model, both targets read off the posterior-mode map",
    "kriging": "Matern GP by maximum likelihood, sampling ignored; kriged map",
    "voronoi": "polygonal (Voronoi) declustering",
    "cell_declus": "cell declustering",
    "ht_kde": "inverse-intensity weighting (kernel intensity estimate)",
    "naive": "sample mean; fraction of samples above the level",
}


def rule(worst):
    return STEP * math.ceil(round(FACTOR * worst / STEP, 9))


rows = [json.loads(l) for l in (HERE / "calibration_runs.jsonl").read_text().splitlines()]
specs = sorted({r["spec"] for r in rows})
by = {}
for r in rows:
    by.setdefault(r["est"], {})[(r["spec"], r["rep"])] = (r["err_mean"], r["err_exceed"])
ref = np.array(list(by["reference"].values()))
wm, we = np.abs(ref[:, 0]).max(), np.abs(ref[:, 1]).max()
print(f"Tolerances {TM} (site_mean) / {TE} (exceed_frac). Rule: the smallest multiple of {STEP} that is at least "
      f"{FACTOR} x the reference's worst absolute error over its {len(ref)} calibration fits: {FACTOR} x {wm:.4f} = "
      f"{FACTOR * wm:.4f} -> {rule(wm):.3f}; {FACTOR} x {we:.4f} = {FACTOR * we:.4f} -> {rule(we):.3f}.\n")
print("| Estimator | Fits | Mean / worst site_mean error | Mean / worst exceed_frac error | Sites passed | "
      "All six passed, same replicate |")
print("|---|---|---|---|---|---|")
for est in LABEL:
    if est not in by:
        continue
    d = by[est]
    e = np.array(list(d.values()))
    ok = (np.abs(e[:, 0]) <= TM) & (np.abs(e[:, 1]) <= TE)
    reps = sorted({rep for _, rep in d if all((s, rep) in d for s in specs)})
    joint = [all(abs(d[(s, rep)][0]) <= TM and abs(d[(s, rep)][1]) <= TE for s in specs) for rep in reps]
    print(f"| {LABEL[est]} | {len(e)} | {np.nanmean(e[:, 0]):+.3f} / {e[np.nanargmax(np.abs(e[:, 0])), 0]:+.3f} | "
          f"{np.nanmean(e[:, 1]):+.3f} / {e[np.nanargmax(np.abs(e[:, 1])), 1]:+.3f} | {np.nanmean(ok):.0%} | "
          f"**{np.mean(joint):.0%}** ({sum(joint)}/{len(joint)}) |")
print("\nReference by hidden parameter set (mean / sd / worst absolute error):\n")
print("| Parameter set | Fits | site_mean | exceed_frac |")
print("|---|---|---|---|")
for s in specs:
    e = np.array([v for (sp, _), v in by["reference"].items() if sp == s])
    print(f"| {s.split('/')[1]} | {len(e)} | {e[:, 0].mean():+.3f} / {e[:, 0].std():.3f} / {np.abs(e[:, 0]).max():.3f} | "
          f"{e[:, 1].mean():+.3f} / {e[:, 1].std():.3f} / {np.abs(e[:, 1]).max():.3f} |")
if abs(rule(wm) - TM) > 1e-9 or abs(rule(we) - TE) > 1e-9:
    sys.exit(f"\nTOL in test_state.py {TOL} does not follow the rule ({rule(wm):.3f}, {rule(we):.3f})")
