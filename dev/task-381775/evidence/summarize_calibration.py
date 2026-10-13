"""Summary of calibration rows: per estimator and hidden spec the bias, SD, worst |error| and pass
rate at a tolerance; and the share of replicates in which all hidden specs pass together.

usage: python summarize_calibration.py TOL FILE.jsonl [FILE.jsonl ...]
"""
import json
import sys
from collections import defaultdict

import numpy as np

tol = float(sys.argv[1])
err = defaultdict(lambda: defaultdict(dict))            # estimator -> spec -> rep -> error
for path in sys.argv[2:]:
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        for k, v in r["est"].items():
            err[k][r["spec"]][r["rep"]] = v - r["truth"] if v == v else float("nan")
specs = sorted({s for e in err.values() for s in e})
print("tolerance %.3f" % tol)
print("| Estimator | " + " | ".join(specs) + " | fits | worst | all pass, same replicate |")
print("|---|" + "---|" * (len(specs) + 3))
for k in err:
    cells, worst, n = [], 0.0, 0
    reps = sorted(set.intersection(*[set(err[k][s]) for s in specs])) if all(s in err[k] for s in specs) else []
    for s in specs:
        v = np.array(list(err[k].get(s, {}).values()), float)
        if not len(v):
            cells.append("-"); continue
        ok = np.isfinite(v)
        n += len(v)
        w = float(np.max(np.abs(v[ok]))) if ok.any() else float("nan")
        worst = max(worst, w) if w == w else worst
        cells.append("%+.3f / %.3f / %.3f / %.0f%%" % (np.mean(v[ok]) if ok.any() else np.nan,
                     np.std(v[ok], ddof=1) if ok.sum() > 1 else 0.0, w,
                     100 * np.mean(ok & (np.abs(np.nan_to_num(v)) <= tol))))
    joint = sum(all(abs(err[k][s][r]) <= tol for s in specs) for r in reps)
    print("| %s | %s | %d | %.3f | %s |" % (k, " | ".join(cells), n, worst,
                                         "%d/%d" % (joint, len(reps)) if reps else "-"))
