"""Worst check / tolerance per shipped hidden file for every method with k0 fits in cal/out (tolerances from
tests/test_state.py). usage: python quick_margins.py"""
import json, re
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1] / "tasks" / "task-392762"
src = (TASK / "tests" / "test_state.py").read_text(encoding="utf-8")
TOL = [float(re.search(rf"^{k} = ([0-9.]+)", src, re.M).group(1)) for k in ("TOL_A", "TOL_RHO", "TOL_F", "TOL_AF")]
gt = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
meths = ["ref", "alt_ar", "alt_mmpp", "indep", "common", "nolevel", "exo", "bursts", "nocomp", "none", "v393492",
         "smoother_s3", "smoother_s15", "ref.noinherit"]
print("tolerances", TOL)
for m in meths:
    out = []
    for h in range(1, 7):
        f = HERE / "cal" / "out" / (f"ref_hidden_{h}_k0.noinherit.json" if m == "ref.noinherit" else f"{m}_hidden_{h}_k0.json")
        if not f.exists():
            out.append(None); continue
        r = json.loads(f.read_text()); t = gt[f"hidden_{h}"]
        A = np.asarray(r["branching_matrix"])
        e = (np.abs(A - t["branching_matrix"]).max(), abs(max(abs(np.linalg.eigvals(A))) - t["spectral_radius"]),
             np.abs(np.subtract(r["endogenous_fraction"], t["endogenous_fraction"])).max(),
             np.abs(np.subtract(r["anticipatory_fraction"], t["anticipatory_fraction"])).max())
        out.append(max(x / y for x, y in zip(e, TOL)))
    done = [x for x in out if x is not None]
    print(f"{m:14s}", " ".join("  -  " if x is None else f"{x:5.2f}" for x in out), f"| fails {sum(x > 1 for x in done)}/{len(done)}")
