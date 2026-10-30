"""Label diagnostic: simulate a proto spec keeping the true causes, fit the reference (copy returning labels),
cross-tabulate true cause vs sampled label, and check disturbances.  usage: python diag_labels.py p2 [sweeps]"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim  # noqa: E402

src = (HERE.parents[2] / "tasks" / "task-392739" / "solution" / "estimate.py").read_text(encoding="utf-8")
src = src.replace("    A = accA / nacc; f = accF / nacc\n", "    globals()['LAST'] = dict(lab=lab.copy(), par=par.copy(), nfol=nfol.copy(), pchild=pchild.copy(), t=t, c=c)\n    A = accA / nacc; f = accF / nacc\n")
mod = {}
exec(compile(src, "est_diag", "exec"), mod)

name = sys.argv[1]; sweeps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
spec = sim.SPECS[name]
t, s, cause, dist = sim.simulate(spec, np.random.default_rng(spec["seed"] + 7000))
d = Path(tempfile.mkdtemp())
sim.write_dataset(d, t, s)
e = mod["fit"](str(d), sweeps=sweeps)
L = mod["LAST"]
assert np.allclose(L["t"], t)
lab = L["lab"]
print("true f", [round(float((cause[s == i] == 2).mean()), 3) for i in range(3)], "est f", e["f"])
print("rows: true cause exo/alarm/resp; cols: label exo/follower/resp (counts)")
for k in range(3):
    print(k, [int(((cause == k) & (lab == j)).sum()) for j in range(3)],
          "mean pchild %.3f" % L["pchild"][cause == k].mean())
isd = (lab == 0) & (L["nfol"] > 0)
truedist = np.isin(np.round(t, 3), np.round(dist, 3))
print("disturbances true", int(truedist.sum()), "est", int(isd.sum()), "both", int((isd & truedist).sum()))
# alarm calls labelled as responses: their parent label and lag
m = (cause == 1) & (lab == 2)
par = L["par"][m]
print("alarm->resp: parent true cause", np.bincount(cause[par], minlength=3).tolist(),
      "parent label", np.bincount(lab[par], minlength=3).tolist(),
      "lag quartiles", np.round(np.percentile(t[m] - t[par], [25, 50, 75, 95]), 2).tolist())
# for missed disturbances: label of the true leader
miss = truedist & ~isd
print("missed true leaders: label", np.bincount(lab[miss], minlength=3).tolist())
print("psi est", e["psi"])
