"""Tolerance calibration of #404510 from the correct methods' fits on the shipped hidden files.

usage: python calibrate_table.py <ground_truth.json> <run dir with <tag>_hidden_k.json> [tags ...]
Rule (exact arithmetic): for each quantity, the smallest multiple of 0.005 that is at least 1.25 times the worst
error over every fit of every correct method (absolute for alpha, b_value, triggered_fraction, hidden_parent_fraction;
relative for missed_events). Default tags: oracle (reference), ind (independent), exact (exact_variant).
"""
import json
import sys
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

gt = json.load(open(sys.argv[1]))
run = Path(sys.argv[2])
tags = sys.argv[3:] or ["oracle", "ind", "exact"]
NAMES = {"oracle": "reference", "ind": "independent", "exact": "exact_variant"}
KEYS = ("alpha", "b_value", "triggered_fraction", "missed_events", "hidden_parent_fraction")
worst = {k: (Decimal(0), "") for k in KEYS}
rows = []
for tag in tags:
    for ds in sorted(gt):
        f = run / f"{tag}_{ds}.json"
        est = json.loads(f.read_text(), parse_float=Decimal)
        t = {k: Decimal(str(v)) for k, v in gt[ds].items()}
        err = {}
        for k in KEYS:
            e = abs(est[k] - t[k])
            if k == "missed_events":
                e = e / t[k]
            err[k] = e
            if e > worst[k][0]:
                worst[k] = (e, f"{NAMES[tag]} {ds}")
        rows.append((NAMES[tag], ds, est, t, err))
print("Calibration fits (%d): estimate / truth (error)" % len(rows))
for name, ds, est, t, err in rows:
    print("  %-13s %-9s alpha %.3f / %.2f (%.4f)  b %.4f / %.2f (%.4f)  f %.4f / %.4f (%.4f)  missed %.1f / %d (%.2f %%)  h %.4f / %.4f (%.4f)" % (
        name, ds, est["alpha"], t["alpha"], err["alpha"], est["b_value"], t["b_value"], err["b_value"],
        est["triggered_fraction"], t["triggered_fraction"], err["triggered_fraction"], est["missed_events"],
        t["missed_events"], 100 * err["missed_events"], est["hidden_parent_fraction"], t["hidden_parent_fraction"],
        err["hidden_parent_fraction"]))
print()
STEP = Decimal("0.005")
CONST = {"alpha": "TOL_ALPHA", "b_value": "TOL_B", "triggered_fraction": "TOL_F", "missed_events": "TOL_M",
         "hidden_parent_fraction": "TOL_H"}
for k in KEYS:
    w, where = worst[k]
    target = Decimal("1.25") * w
    tol = (target / STEP).to_integral_value(rounding=ROUND_CEILING) * STEP
    kind = "relative" if k == "missed_events" else "absolute"
    print("%s = %s  (%s; worst %.4f at %s; 1.25 x %.4f = %.4f -> %s)" % (CONST[k], tol, kind, w, where, w, target, tol))
