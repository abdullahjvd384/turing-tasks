"""Structurally independent correct estimator (positive control `comparator`).

Same exact photon-by-photon likelihood machinery as the reference (solution/estimate.py, imported), but a
different model class for both unstated structures:
  * dynamic disorder: Z is a three-level nearest-neighbour (birth-death) Markov chain whose three levels AND
    four switching rates are free (free support), instead of the reference's fixed grid of four levels with a
    redraw kernel and free weights; k_LH = sum_k pi_k z_k over the chain's stationary law pi;
  * dark periods: a three-phase hyperexponential law instead of two phases.
Fit: the reference's no-disorder stage, then this model on a third of the molecules, then on all of them.
"""
import os
import sys

import numpy as np
from scipy.special import expit

try:
    import oracle_core as O                    # inside a control directory
except ImportError:                             # in the repository: solution/evidence/ -> solution/
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    import estimate as O

NDC = 3


def unpack(th):
    th = np.clip(th, -12.0, 9.0)                # keeps every rate and expm finite
    P = {"kHL": np.exp(th[0])}
    eD = expit(th[1]); eL = eD + (1 - eD) * expit(th[2]); eH = eL + (1 - eL) * expit(th[3])
    P.update(eD=eD, eL=eL, eH=eH)
    lz1 = th[4]; lz2 = lz1 + np.exp(th[5]); lz3 = lz2 + np.exp(th[6])
    P["z"] = np.exp([lz1, lz2, lz3])
    P["r"] = np.exp(th[7:11])                   # 1->2, 2->1, 2->3, 3->2
    p = np.exp(np.concatenate([[0.0], th[12:12 + NDC - 1]]))
    P.update(kb=np.exp(th[11]), pj=p / p.sum(), rj=np.exp(th[12 + NDC - 1:12 + 2 * NDC - 1]))
    G = np.zeros((3, 3))
    G[0, 1], G[1, 0], G[1, 2], G[2, 1] = P["r"]
    np.fill_diagonal(G, -G.sum(1))
    P["G"] = G
    P["pi"] = O._stat(G)
    P["kLH"] = float(P["pi"] @ P["z"])
    return P


def build_th(th):
    P = unpack(th)
    Q1 = np.zeros((6, 6))
    for a in range(3):
        Q1[a, 3 + a] = P["kHL"]
        Q1[3 + a, a] = P["z"][a]
        for c in range(2):
            for b in range(3):
                if b != a:
                    Q1[3 * c + a, 3 * c + b] += P["G"][a, b]
    np.fill_diagonal(Q1, -Q1.sum(1))
    Q2 = np.zeros((1 + NDC, 1 + NDC))
    for j in range(NDC):
        Q2[0, 1 + j] = P["kb"] * P["pj"][j]
        Q2[1 + j, 0] = P["rj"][j]
    np.fill_diagonal(Q2, -Q2.sum(1))
    eps = np.zeros((6, 1 + NDC))
    eps[:3, 0] = P["eH"]; eps[3:, 0] = P["eL"]; eps[:, 1:] = P["eD"]
    return Q1, Q2, np.stack([1 - eps, eps])


def _fit(data, th0, nchunk, budget):
    from scipy.optimize import minimize
    best = {"f": np.inf, "x": th0.copy()}

    def f(th):
        if O.time.time() - O.T0 > budget:
            raise O._Budget
        try:
            ll, g = O.value_and_grad(th, data, build_th, nchunk)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return 1e300, np.zeros_like(th)
        if not (np.isfinite(ll) and np.all(np.isfinite(g))):
            return 1e300, np.zeros_like(th)
        if -ll < best["f"]:
            best.update(f=-ll, x=th.copy())
        return -ll, -g

    try:
        r = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
        return r.x if r.fun <= best["f"] else best["x"]
    except O._Budget:
        return best["x"]


def estimate(data_dir):
    nchunk = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    nchunk = max(1, min(8, nchunk, O.nb.config.NUMBA_NUM_THREADS))
    O.nb.set_num_threads(nchunk)
    data = O.load(data_dir)
    th1, P1 = O.fit(data, 1, O.ND, O.initial(data, O.ND), nchunk, budget=150.0)
    g = P1["kLH"]
    th0 = np.concatenate([[th1[0]], th1[2:5],
                          [np.log(0.5 * g), np.log(np.log(2.0)), np.log(np.log(2.0))],
                          np.log([0.02, 0.02, 0.02, 0.02]),
                          [th1[5]], [0.0, -1.0], np.log([5.0, 1.0, 0.2])])
    th2 = _fit(O.subset(data, 1 / 3), th0, nchunk, budget=330.0)
    th3 = _fit(data, th2, nchunk, budget=O.TIME_BUDGET)
    P = unpack(th3)
    return {"k_HL": float(P["kHL"]), "k_LH": P["kLH"]}


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(estimate(a.data_dir), fh)
