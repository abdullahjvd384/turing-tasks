"""Free fit only (convergence check of profile_scored.ecm on one hidden file).
usage: python free_fit_check.py <task_dir> <hidden_k>"""
import json, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np
sys.argv = [sys.argv[0], sys.argv[1], "unused", sys.argv[2]]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import profile_scored as S  # noqa: E402
R = S.R
ds = sys.argv[3]
tmp = Path(tempfile.mkdtemp(prefix="ffc_"))
for f in (S.TASK / "tests" / "data" / ds).iterdir():
    shutil.copy(f, tmp / f.name.replace("hidden_", ""))
P = R.prep(str(tmp)); lam = R.empirical_rates(str(tmp)); shutil.rmtree(tmp)
n = np.bincount(P["c"], minlength=3).astype(float)
start = dict(A=np.full((3, 3), 0.05), cpar=np.full(3, 3.0), gpar=np.full(3, 0.6),
             phi=np.repeat((0.5 * n / P["expo"].sum())[:, None], R.K, 1), sigma=0.4, p=1.0 - np.exp(-R.DT / 600.0))
t0 = time.time()
fr = S.ecm(P, lam, start)
A = np.asarray(fr["A"])
print(json.dumps(dict(dataset=ds, ll=fr["ll"], iters=fr["iters"], converged=fr["converged"], last_step=fr["last_step"],
                      max_drop=fr["max_drop"], seconds=round(time.time() - t0), kappa=R.derived(A, lam)[0].round(3).tolist())))
