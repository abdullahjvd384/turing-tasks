"""usage: python run_hidden.py <estimate_module_dir> <module> <out.jsonl> [sets...]  (runs hidden sets in 2 processes)"""
import json, shutil, sys, tempfile, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
MOD_DIR, MOD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SETS = sys.argv[4:] or [f"hidden_{i}" for i in range(1, 7)]
TASK = Path("tasks/task-393474")
def one(ds):
    sys.path.insert(0, MOD_DIR); E = __import__(MOD)
    truth = json.loads((TASK / "tests/data/ground_truth.json").read_text())[ds]
    tmp = Path(tempfile.mkdtemp(prefix="rh_"))
    for f in (TASK / "tests/data" / ds).iterdir():
        shutil.copy(f, tmp / f.name.replace("hidden_", ""))
    t0 = time.time(); r = E.estimate(str(tmp)); shutil.rmtree(tmp)
    A = np.asarray(r["branching_matrix"]); T = np.asarray(truth["branching_matrix"])
    return dict(ds=ds, form=truth["level_form"], maxA=float(np.abs(A - T).max()),
                rho=float(np.max(np.abs(np.linalg.eigvals(A))) - truth["spectral_radius"]),
                maxf=float(np.abs(np.asarray(r["endogenous_fraction"]) - truth["endogenous_fraction"]).max()),
                sec=round(time.time() - t0), A=np.round(A, 3).tolist())
if __name__ == "__main__":
    with Pool(2) as p:
        for row in p.imap_unordered(one, SETS):
            open(OUT, "a").write(json.dumps(row) + "\n")
            print(row["ds"], row["form"], "maxA %.3f rho %+.3f maxf %.3f %ss" % (row["maxA"], row["rho"], row["maxf"], row["sec"]), flush=True)
