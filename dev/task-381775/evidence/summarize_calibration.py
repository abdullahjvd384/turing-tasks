"""Summarise calibration_runs.jsonl per estimator x hidden spec, both targets, and the probability that a
replicate passes every check on all six hidden sites at candidate tolerances.
usage: python summarize_calibration.py [TOL_MEAN TOL_EXCEED]"""
import collections, json, sys
from pathlib import Path
import numpy as np
rows = [json.loads(l) for l in (Path(__file__).parent / "calibration_runs.jsonl").read_text().splitlines()]
tm = float(sys.argv[1]) if len(sys.argv) > 1 else 0.12
te = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
E = collections.defaultdict(lambda: collections.defaultdict(dict))
for r in rows:
    E[r["est"]][r["spec"]][r["rep"]] = (r["err_mean"], r["err_exceed"])
specs = sorted({r["spec"] for r in rows})
for e, d in E.items():
    print(f"== {e}")
    for k, lab in ((0, "site_mean"), (1, "exceed_frac")):
        cells, worst = [], 0.0
        for s in specs:
            v = np.array([t[k] for t in d[s].values()]) if d[s] else np.array([np.nan])
            worst = max(worst, np.nanmax(np.abs(v)))
            cells.append(f"{np.nanmean(v):+.3f}/{np.nanstd(v):.3f}/{np.nanmax(np.abs(v)):.3f}")
        print(f"   {lab:11s} " + " ".join(f"{c:>20s}" for c in cells) + f"   worst {worst:.3f}")
    reps = set.intersection(*[set(d[s]) for s in specs]) if all(d[s] for s in specs) else set()
    if reps:
        ok = [all(abs(d[s][r][0]) <= tm and abs(d[s][r][1]) <= te for s in specs) for r in reps]
        print(f"   P(pass all six | TOL {tm}/{te}) = {np.mean(ok):.2f} over {len(reps)} complete replicates")
print("cells per spec (" + ", ".join(s.split('/')[1] for s in specs) + "): mean / sd / worst |error|")
