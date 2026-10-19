"""Summarise calibration_runs.jsonl: per spec and estimator, bias/SD/max|err|, and pass rates
for candidate tolerances (median, q95)."""
import json, sys, collections
import numpy as np
from pathlib import Path
rows = [json.loads(l) for l in (Path(__file__).resolve().parent / "calibration_runs.jsonl").read_text().splitlines()]
tm = float(sys.argv[1]) if len(sys.argv) > 1 else 0.30
tq = float(sys.argv[2]) if len(sys.argv) > 2 else 1.20
E = collections.defaultdict(list)
for r in rows:
    for k, v in r["est"].items():
        E[(r["spec"], k)].append((v[0] - r["truth"]["median"], v[1] - r["truth"]["q95"]))
specs = sorted({r["spec"] for r in rows}, key=lambda s: (s.startswith("hidden"), s))
ests = list(rows[0]["est"])
print(f"tolerances: median {tm}, q95 {tq}")
for k in ests:
    print(f"\n== {k}")
    for s in specs:
        a = np.array(E[(s, k)])
        ok = (np.abs(a[:, 0]) <= tm) & (np.abs(a[:, 1]) <= tq)
        print(f"  {s:11s} n={len(a):3d} med {a[:,0].mean():+.3f}±{a[:,0].std():.3f} (max {np.abs(a[:,0]).max():.2f})"
              f"  q95 {a[:,1].mean():+.3f}±{a[:,1].std():.3f} (max {np.abs(a[:,1]).max():.2f})  pass {ok.mean():.0%}")
# joint pass over the six hidden specs, same replicate
reps = sorted({r["rep"] for r in rows})
for k in ests:
    joint = []
    for rep in reps:
        rr = [r for r in rows if r["rep"] == rep and r["spec"].startswith("hidden")]
        if len(rr) < 6:
            continue
        joint.append(all(abs(r["est"][k][0] - r["truth"]["median"]) <= tm and abs(r["est"][k][1] - r["truth"]["q95"]) <= tq for r in rr))
    if joint:
        print(f"joint hidden pass {k:18s} {np.mean(joint):.0%} of {len(joint)}")
