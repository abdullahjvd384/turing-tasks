"""Profile likelihood of the scored rates on the shipped hidden files (task 393534).

usage: python profile.py <tol_HL> <tol_LH> <out.jsonl> hidden_k [...]
For each file: the reference's maximum (theta from calibration_runs.jsonl, r = 0, refitted to be sure), then
four constrained refits with ln k_HL or ln k_LH pinned at ln(truth) -/+ tol and every other parameter (the
modulation weights, kernel rates, blinking and dark-phase parameters, colour probabilities) maximised. Records
the drop of the log-likelihood from the maximum; the identifiability requirement is drop >= 3.0 at every point.
k_LH is pinned through k_LH0 = target / sum_k pi_k z_k (the other parameters stay free)."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

TASK = Path(__file__).resolve().parents[3] / "tasks" / "task-393534"
sys.path.insert(0, str(TASK / "solution"))
import estimate as O  # noqa: E402

HERE = Path(__file__).resolve().parent


def full_theta(red, which, target):
    """Insert the pinned coordinate: which = 0 pins ln k_HL; which = 1 pins ln k_LH (through k_LH0)."""
    th = np.insert(red, which, 0.0)
    if which == 0:
        th[0] = target
    else:
        P = O.unpack(th, O.K, O.ND)
        th[1] = target - math.log(float(P["pi"] @ P["z"]))
    return th


def main():
    tol = {0: float(sys.argv[1]), 1: float(sys.argv[2])}
    out = sys.argv[3]
    nchunk = max(1, min(8, O.nb.config.NUMBA_NUM_THREADS)); O.nb.set_num_threads(nchunk)
    truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
    cal = {r["name"]: r for r in map(json.loads, open(HERE / "calibration_runs.jsonl"))
           if r["method"] == "ref" and r["r"] == 0}
    bld = lambda th: O.build(O.unpack(th, O.K, O.ND))
    for name in sys.argv[4:]:
        import shutil, tempfile
        d = Path(tempfile.mkdtemp(prefix="prof_"))
        for f in ("photons.csv", "molecules.csv"):
            shutil.copy(TASK / "tests" / "data" / name / f"hidden_{f}", d / f)
        data = O.load(d)
        O.T0 = time.time()
        th_hat, P = O.fit(data, O.K, O.ND, np.asarray(cal[name]["theta"]), nchunk, budget=1e9)
        l_hat = O.value_and_grad(th_hat, data, bld, nchunk)[0]
        for which, key in ((0, "k_HL"), (1, "k_LH")):
            for sign in (-1, 1):
                target = math.log(truth[name][key]) + sign * tol[which]
                f = lambda red: tuple(-v for v in _vg(red, which, target, data, bld, nchunk))
                x0 = np.delete(th_hat, which)
                t0 = time.time()
                r = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
                rec = {"name": name, "rate": key, "boundary": "truth" + ("+" if sign > 0 else "-") + "tol",
                       "ln_boundary": target, "ln_hat": math.log(P["kHL"] if which == 0 else P["kLH"]),
                       "loglik_max": l_hat, "loglik_boundary": -r.fun, "drop": l_hat + r.fun,
                       "iterations": int(r.nit), "sec": round(time.time() - t0, 1)}
                print(json.dumps(rec), flush=True)
                with open(out, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")


def _vg(red, which, target, data, bld, nchunk):
    """Value and gradient in the reduced coordinates (chain rule through full_theta by forward differences of
    the cheap map; the likelihood gradient itself is exact)."""
    th = full_theta(red, which, target)
    ll, g = O.value_and_grad(th, data, bld, nchunk)
    if which == 0:
        return ll, np.delete(g, 0)
    # d th[1] / d red_j through the stationary mean of the levels
    gr = np.delete(g, 1).copy()
    h = 1e-7
    for j in range(len(red)):
        r2 = red.copy(); r2[j] += h
        gr[j] += g[1] * (full_theta(r2, which, target)[1] - th[1]) / h
    return ll, gr


if __name__ == "__main__":
    main()
