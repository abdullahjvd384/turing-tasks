"""Structurally independent comparator for patient-initiated-visit-multistate-progression.

Not the reference: a DISCRETE-TIME hidden Markov model on a one-day grid, with a different class for
the visit-hazard shape g, fitted by maximum likelihood.

  * Each patient's follow-up is cut into whole days counted from the entry visit; the condition moves
    from day to day by P = expm(T), T the sub-generator of the living conditions (death = lost mass).
  * On every day after the entry day, a visit happens with probability 1 - exp(-g(u) lam[X]), u = whole
    days since the previous visit day, X the condition on that day; a visit day multiplies by that
    probability and by the misclassification probability of the recorded condition, a day without a
    visit by exp(-g(u) lam[X]). Several visits on one day count as one visit day with every recorded
    condition multiplied in.
  * log g is a continuous piecewise-LINEAR function of log(1 + u) (hat-function basis on fixed knots
    0, 7, 30, 90, 180, 365, 2000 days), not the reference's piecewise-constant function of u.
  * the last, partial day ends in death (density alpha expm(T r) d) or censoring (alpha expm(T r) 1).

Every parameter (q12, q21, q23, q32, d1..d3, lam, the spline coefficients, four misclassification
probabilities, the entry distribution) is fitted jointly with L-BFGS-B. Output as the reference.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import numba

ZKNOTS = np.log1p(np.array([0.0, 7.0, 30.0, 90.0, 180.0, 365.0, 2000.0]))
REF_KNOT = 3


def _prep(data_dir):
    v = pd.read_csv(os.path.join(data_dir, "visits.csv")).sort_values(["patient", "time"], kind="mergesort")
    pt = pd.read_csv(os.path.join(data_dir, "patients.csv")).set_index("patient").sort_index()
    pid = v["patient"].to_numpy()
    day = np.floor(v["time"].to_numpy()).astype(np.int64)
    cond = v["condition"].to_numpy().astype(np.int64) - 1
    bounds = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1], True])
    st_u, st_obs0, st_obs1 = [], [], []         # per day: days since the previous visit day, recorded conditions
    p0, pn, pr, pd_, po = [], [], [], [], []
    ex = pt["exit"].to_dict()
    di = pt["died"].to_dict()
    for b in range(len(bounds) - 1):
        lo, hi = bounds[b], bounds[b + 1]
        p = int(pid[lo])
        tau = float(ex[p])
        nfull = int(np.floor(tau))
        visits = {}
        for k in range(lo + 1, hi):
            visits.setdefault(int(day[k]), []).append(int(cond[k]))
        p0.append(len(st_u))
        po.append(int(cond[lo]))
        last = 0
        for dd in range(1, nfull + 1):
            u = dd - last
            obs = visits.get(dd)
            st_u.append(u)
            if obs is None:
                st_obs0.append(-1)
                st_obs1.append(-1)
            else:
                st_obs0.append(obs[0])
                st_obs1.append(obs[-1] if len(obs) > 1 else -1)
                last = dd
        # visits on the final partial day (rare) are folded into the last full day's record
        pn.append(len(st_u) - p0[-1])
        pr.append(tau - nfull)
        pd_.append(int(di[p]))
    a = lambda x, t: np.asarray(x, t)
    return dict(st_u=a(st_u, np.int64), st_obs0=a(st_obs0, np.int64), st_obs1=a(st_obs1, np.int64),
                p0=a(p0, np.int64), pn=a(pn, np.int64), pr=a(pr, float), pdied=a(pd_, np.int64), pobs0=a(po, np.int64))


@numba.njit(parallel=True)
def _ll(V, Vi, mu, ptab, Em, pi0, dv, st_u, st_obs0, st_obs1, p0, pn, pr, pdied, pobs0):
    n = p0.shape[0]
    out = np.zeros(n)
    P = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            acc = 0.0
            for k in range(3):
                acc += V[i, k] * np.exp(mu[k]) * Vi[k, j]
            P[i, j] = acc
    for p in numba.prange(n):
        a = np.empty(3)
        b = np.empty(3)
        s = 0.0
        for k in range(3):
            a[k] = pi0[k] * Em[k, pobs0[p]]
            s += a[k]
        ll = np.log(s)
        for k in range(3):
            a[k] /= s
        for t in range(p0[p], p0[p] + pn[p]):
            for j in range(3):
                acc = 0.0
                for k in range(3):
                    acc += a[k] * P[k, j]
                b[j] = acc
            u = st_u[t]
            o0 = st_obs0[t]
            o1 = st_obs1[t]
            s = 0.0
            for j in range(3):
                pv = ptab[u, j]
                if o0 < 0:
                    b[j] *= 1.0 - pv
                else:
                    b[j] *= pv * Em[j, o0]
                    if o1 >= 0:
                        b[j] *= Em[j, o1]
                s += b[j]
            if s <= 0.0:
                ll += -1e6
                break
            ll += np.log(s)
            for j in range(3):
                a[j] = b[j] / s
        r = pr[p]
        s = 0.0
        for j in range(3):
            acc = 0.0
            for k in range(3):
                e = 0.0
                for m in range(3):
                    e += V[k, m] * np.exp(mu[m] * r) * Vi[m, j]
                acc += a[k] * e
            s += acc * (dv[j] if pdied[p] == 1 else 1.0)
        ll += np.log(max(s, 1e-300))
        out[p] = ll
    return out.sum()


def _hats(z):
    """Hat-function basis on ZKNOTS evaluated at z (linear interpolation weights)."""
    B = np.zeros((len(z), len(ZKNOTS)))
    zc = np.clip(z, ZKNOTS[0], ZKNOTS[-1])
    idx = np.clip(np.searchsorted(ZKNOTS, zc, side="right") - 1, 0, len(ZKNOTS) - 2)
    w = (zc - ZKNOTS[idx]) / (ZKNOTS[idx + 1] - ZKNOTS[idx])
    B[np.arange(len(z)), idx] = 1 - w
    B[np.arange(len(z)), idx + 1] += w
    return B


def estimate(data_dir):
    d = _prep(data_dir)
    umax = int(d["st_u"].max()) + 1
    B = _hats(np.log1p(np.arange(umax, dtype=float)))
    nb = len(ZKNOTS)
    v = pd.read_csv(os.path.join(data_dir, "visits.csv"))
    # crude starting values (time between visits spent in the earlier recorded condition)
    c = v["condition"].to_numpy() - 1
    t = v["time"].to_numpy()
    same = v["patient"].to_numpy()[1:] == v["patient"].to_numpy()[:-1]
    dt = np.diff(t)[same]
    occ = np.bincount(c[:-1][same], weights=dt, minlength=3) + 1.0
    cnt = np.zeros((3, 3))
    np.add.at(cnt, (c[:-1][same], c[1:][same]), 1.0)
    nv = np.bincount(c[1:][same], minlength=3) + 1.0
    th0 = np.r_[np.log(np.maximum(cnt[[0, 1, 1, 2], [1, 0, 2, 1]], 1) / occ[[0, 1, 1, 2]]),
                np.log([2e-5, 1e-4, 5e-4]), np.log(nv / occ), np.zeros(nb - 1), np.full(4, np.log(0.5)), 0.0, -1.0]

    def unpack(th):
        q = np.exp(th[0:4]); dv = np.exp(th[4:7]); lam = np.exp(th[7:10])
        beta = np.insert(th[10:10 + nb - 1], REF_KNOT, 0.0)
        e = 0.3 / (1 + np.exp(-th[10 + nb - 1:14 + nb - 1]))
        z = np.r_[0.0, th[14 + nb - 1:16 + nb - 1]]
        pi0 = np.exp(z - z.max()); pi0 /= pi0.sum()
        return q, dv, lam, beta, e, pi0

    def nll(th):
        q, dv, lam, beta, e, pi0 = unpack(th)
        q12, q21, q23, q32 = q
        T = np.array([[-(q12 + dv[0]), q12, 0.0], [q21, -(q21 + q23 + dv[1]), q23], [0.0, q32, -(q32 + dv[2])]])
        dd = np.array([1.0, np.sqrt(T[1, 0] / T[0, 1]), np.sqrt(T[1, 0] / T[0, 1] * T[2, 1] / T[1, 2])])
        S = (T * dd[None, :]) / dd[:, None]
        mu, U = np.linalg.eigh(0.5 * (S + S.T))
        V = np.diag(dd) @ U
        Vi = U.T @ np.diag(1.0 / dd)
        g = np.exp(B @ beta)
        ptab = 1.0 - np.exp(-g[:, None] * lam[None, :])
        E = np.array([[1 - e[0], e[0], 0.0], [e[1], 1 - e[1] - e[2], e[2]], [0.0, e[3], 1 - e[3]]])
        return -_ll(V, Vi, mu, ptab, E, pi0, dv, d["st_u"], d["st_obs0"], d["st_obs1"], d["p0"], d["pn"], d["pr"],
                    d["pdied"], d["pobs0"])

    res = minimize(nll, th0, method="L-BFGS-B", options=dict(maxiter=3000, maxfun=200000, ftol=1e-12, gtol=1e-6))
    res = minimize(nll, res.x, method="L-BFGS-B", options=dict(maxiter=3000, maxfun=200000, ftol=1e-13, gtol=1e-7))
    q = np.exp(res.x[0:4])
    return {"q12": float(q[0]), "q21": float(q[1]), "q23": float(q[2]), "q32": float(q[3])}


if __name__ == "__main__":
    import sys
    print(json.dumps(estimate(sys.argv[1])))
