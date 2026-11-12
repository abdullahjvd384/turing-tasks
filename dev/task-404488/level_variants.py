"""Write solution/evidence/level_variants.{txt,json}: fits/smooth600 and fits/smooth3600 on the six hidden files."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evalfits import errors
EV = os.path.join(HERE, "..", "..", "tasks", "task-404488", "solution", "evidence")
TOL = dict(A=0.085, rho=0.090, f=0.035, q=0.040)
lines = ["Level-form check (not a control): the reference model with the sampled level replaced by a Gaussian smoother of",
         "the exogenous counts (estimate.fit(level='smooth:W')), on the six hidden files; worst check / its bound per file.",
         "Answers in level_variants.json (keyed by hidden file).", ""]
out = {}
for w in ("600", "3600"):
    r = []
    for h in range(1, 7):
        a = json.load(open(os.path.join(HERE, "fits", f"smooth{w}", f"hidden_{h}.json")))
        t = json.load(open(os.path.join(HERE, "hiddenview", f"hidden_{h}", "truth.json")))
        e = errors(a, t); r.append(max(abs(e[k]) / TOL[k] for k in TOL))
        out.setdefault(f"smooth{w}", {})[f"hidden_{h}"] = {k: a[k] for k in ("branching_matrix", "endogenous_fraction", "abandoned_share")}
    lines.append(f"smooth{w:<5s} (width {w} s): " + "  ".join(f"{x:.2f}" for x in r) + f"   files outside the bounds: {sum(x > 1 for x in r)}/6")
open(os.path.join(EV, "level_variants.txt"), "w", newline="\n").write("\n".join(lines) + "\n")
json.dump(out, open(os.path.join(EV, "level_variants.json"), "w", newline="\n"), indent=1)
print("\n".join(lines))
