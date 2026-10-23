"""Calibration and identifiability records for task 393534.

usage: python calibrate.py <out.jsonl> <method> <name:r> [<name:r> ...]
  method: ref | comparator
  name:r  hidden spec name and replicate (r = 0: the shipped hidden file; r >= 1: fresh seed seed + 1000 r)
For the reference on r = 0 it also records the observed-information standard errors of ln k_HL and ln k_LH
(Hessian by central differences of the exact gradient) and the fitted parameter vector."""
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[3] / "tasks" / "task-393534"
sys.path.insert(0, str(TASK / "solution"))
sys.path.insert(0, str(TASK / "tests"))
import estimate as O            # noqa: E402
import generate_data as G       # noqa: E402

O.TIME_BUDGET = 1e9


def data_for(name, r):
    p = G.spec(name)
    d = Path(tempfile.mkdtemp(prefix="cal_"))
    if r == 0:
        import shutil
        for f in ("photons.csv", "molecules.csv"):
            shutil.copy(TASK / "tests" / "data" / name / f"hidden_{f}", d / f)
    else:
        G.write(G.simulate(p, p["seed"] + 1000 * r), d)
    return d, p


def ref_fit(d, nchunk):
    O.T0 = time.time()
    data = O.load(d)
    th1, _ = O.fit(data, 1, O.ND, O.initial(data, O.ND), nchunk, budget=1e9)
    th0 = np.concatenate([th1[:5], np.zeros(O.K - 1), [np.log(0.03), np.log(0.03)], th1[5:]])
    th2, _ = O.fit(O.subset(data, 1 / 3), O.K, O.ND, th0, nchunk, budget=1e9)
    th, P = O.fit(data, O.K, O.ND, th2, nchunk, budget=1e9)
    return data, th, P


def se(data, th, nchunk):
    bld = lambda x: O.build(O.unpack(x, O.K, O.ND))
    g = lambda x: -O.value_and_grad(x, data, bld, nchunk)[1]
    n = len(th); H = np.zeros((n, n)); h = 1e-4
    for j in range(n):
        e = np.zeros(n); e[j] = h
        H[:, j] = (g(th + e) - g(th - e)) / (2 * h)
    H = (H + H.T) / 2
    C = np.linalg.pinv(H)
    q = lambda x: np.array([math.log(O.unpack(x, O.K, O.ND)["kHL"]), math.log(O.unpack(x, O.K, O.ND)["kLH"])])
    J = np.array([(q(th + np.eye(n)[j] * 1e-6) - q(th - np.eye(n)[j] * 1e-6)) / 2e-6 for j in range(n)]).T
    return np.sqrt(np.diag(J @ C @ J.T)), float(np.linalg.eigvalsh(H).min())


def main():
    out, method = sys.argv[1], sys.argv[2]
    nchunk = max(1, min(8, O.nb.config.NUMBA_NUM_THREADS))
    O.nb.set_num_threads(nchunk)
    for item in sys.argv[3:]:
        name, r = item.split(":"); r = int(r)
        d, p = data_for(name, r)
        t0 = time.time()
        rec = {"name": name, "r": r, "method": method}
        if method == "ref":
            data, th, P = ref_fit(d, nchunk)
            rec.update(k_HL=float(P["kHL"]), k_LH=float(P["kLH"]))
            if r == 0:
                s, mineig = se(data, th, nchunk)
                rec.update(se_ln_k_HL=float(s[0]), se_ln_k_LH=float(s[1]), hess_min_eig=mineig, theta=th.tolist())
        else:
            import importlib.util
            spec = importlib.util.spec_from_file_location("comparator", TASK / "solution" / "evidence" / "comparator.py")
            C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
            O.T0 = time.time()
            rec.update(C.estimate(str(d)))
        rec["err_ln_k_HL"] = math.log(rec["k_HL"] / p["kHL"])
        rec["err_ln_k_LH"] = math.log(rec["k_LH"] / p["kLH"])
        rec["sec"] = round(time.time() - t0, 1)
        print(json.dumps(rec), flush=True)
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
