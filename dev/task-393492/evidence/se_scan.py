"""Reference fit + observed-information standard errors of ln q on each shipped hidden file (dev only).

usage: python se_scan.py <out.jsonl> <dataset> [<dataset> ...]
The profile log-likelihood of ln q_k drops by about 0.5 ((x - ln q_hat) / se_k)^2, so the smallest tolerance
with both boundaries >= 3.0 units below the maximum is |ln q_hat - ln q| + sqrt(6) se_k (quadratic
approximation; verified afterwards by the real profile scan, profile.py).
"""
import json
import math
import os
import sys
import tempfile
import shutil
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-393492"
sys.path.insert(0, str(TASK / "solution"))
import numpy as np  # noqa: E402
import estimate as E  # noqa: E402

TRUTH = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())


def hessian(f, x, h=1e-3):
    n = len(x)
    H = np.zeros((n, n))
    f0 = f(x)
    fp = np.array([f(x + h * np.eye(n)[i]) for i in range(n)])
    for i in range(n):
        for j in range(i, n):
            e = np.zeros(n); e[i] += h; e[j] += h
            H[i, j] = H[j, i] = (f(x + e) - fp[i] - fp[j] + f0) / h ** 2
    return H


def main():
    out = Path(sys.argv[1])
    for ds in sys.argv[2:]:
        d = tempfile.mkdtemp(prefix=f"se_{ds}_")
        for n in ("visits.csv", "patients.csv"):
            shutil.copyfile(TASK / "tests" / "data" / ds / f"hidden_{n}", Path(d) / n)
        est, model, res, th, names = E.fit(d, "full", return_model=True)
        H = hessian(model.nll, th)
        cov = np.linalg.pinv(H)
        row = dict(dataset=ds, estimate=est, nll=float(res.fun), nit=int(res.nit), nfev=int(res.nfev))
        for k in ("q12", "q21", "q23", "q32"):
            i = names.index("l" + k)
            se = float(math.sqrt(max(cov[i, i], 0.0)))
            err = math.log(est[k] / TRUTH[ds][k])
            row[k] = dict(err=err, se=se, tol_needed=abs(err) + math.sqrt(6.0) * se)
        with open(out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(ds, {k: (round(row[k]["err"], 3), round(row[k]["se"], 3), round(row[k]["tol_needed"], 3))
                   for k in ("q12", "q21", "q23", "q32")}, "nit", res.nit, "nfev", res.nfev, flush=True)
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
