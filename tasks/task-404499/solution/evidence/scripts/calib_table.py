"""Calibration table and tolerance rule for #404499 (README, Calibration).

Rule: each tolerance is the smallest multiple of 0.01 that is at least 1.25 x the worst absolute error of the two
correct estimators (the reference and the comparator twoexp) over every calibration fit of the six HIDDEN parameter
sets (fresh seeds, spec seed + 100000 r). Development-spec fits of the reference are listed for information.
usage: python calib_table.py > evidence/calibration_table.txt
"""
import json
import math
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in ("calib/calib_runs.jsonl", "calib/calib_runs_twoexp.jsonl"):
    for line in open(os.path.join(HERE, f), encoding="utf-8"):
        r = json.loads(line)
        rows.append(dict(spec=r["spec"], method=r.get("method", "ref"), rep=r["rep"], sec=r["sec"],
                         nit=r["diag"]["nit"], guard="time guard" in r["diag"].get("rounds", []) or r["diag"]["nit"] == 0,
                         eA=float(np.abs(r["err"]["A"]).max()), erho=abs(r["err"]["rho"]),
                         ef=float(np.abs(r["err"]["f"]).max())))

print("Calibration fits (fresh seeds; errors = max |entry error| / |spectral-radius error| / max |fraction error|)")
by = defaultdict(list)
for r in rows:
    by[(r["spec"], r["method"])].append(r)
print(f"{'spec':18s} {'method':7s} {'n':>2s} {'worst A':>8s} {'worst rho':>9s} {'worst f':>8s} {'median A':>8s} {'sec':>12s} guard")
for (spec, m), rs in sorted(by.items()):
    eA = [r["eA"] for r in rs]; er = [r["erho"] for r in rs]; ef = [r["ef"] for r in rs]; sec = [r["sec"] for r in rs]
    print(f"{spec:18s} {m:7s} {len(rs):2d} {max(eA):8.3f} {max(er):9.3f} {max(ef):8.3f} {np.median(eA):8.3f} "
          f"{min(sec):5.0f}-{max(sec):5.0f} {sum(r['guard'] for r in rs)}")
hid = [r for r in rows if r["spec"].startswith("hidden")]
worst = {k: max(r[k] for r in hid) for k in ("eA", "erho", "ef")}
tol = {k: math.ceil(round(1.25 * v / 0.01, 9)) * 0.01 for k, v in worst.items()}
print(f"\nhidden-spec fits used for the rule: {len(hid)} ({sum(r['method'] == 'ref' for r in hid)} reference, "
      f"{sum(r['method'] == 'twoexp' for r in hid)} comparator)")
for k, name in (("eA", "matrix entry"), ("erho", "spectral radius"), ("ef", "endogenous fraction")):
    print(f"  {name:20s}: 1.25 x {worst[k]:.4f} = {1.25 * worst[k]:.4f} -> {tol[k]:.2f}")
print(f"  95th percentiles (hidden fits): A {np.percentile([r['eA'] for r in hid], 95):.3f}, rho "
      f"{np.percentile([r['erho'] for r in hid], 95):.3f}, f {np.percentile([r['ef'] for r in hid], 95):.3f}")
