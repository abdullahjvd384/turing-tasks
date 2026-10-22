"""Profile likelihood of every scored quantity on every hidden file (task 393545, v4; REVIEW_CHECKS D3b).

Model: the reference's heterogeneous-animal HSMM (solution/estimate.py): tempo weights w on the grid THETA, base
histograms h_E, h_T, emissions. Scored functionals (the reference's outputs):
    mean_s = sum_k w_k mu_s(theta_k; h_s)          (mu_s(theta_k; h_s) = c_s[k] . h_s, linear in h_s)
    sd_E   = sqrt(sum_k w_k mu_E,k^2 - mean_E^2)

Stage "free": the reference fit continued until the log-likelihood gains less than 1e-3 per EM iteration; the
state is saved. Stage "con": the functional pinned at truth x (1 -/+ tol), warm-started from the free state, by
ECM (each iteration: exact E-step, then a constrained w-step, then a constrained h-step, then the emissions):
  * mean_s: w_k = A_k / (n + eta (mu_k - t)) with eta by root finding; h_s[b] = m_b / (kappa + g_b + eta' (G_b - t))
    (G_b = sum_k w_k c_s[k, b], g_b the stationary-start term), kappa and eta' by nested root finding;
  * sd_E: SLSQP over w (9 weights) and over h_E (the encamped histogram) with the quadratic constraint, exact
    gradients; h_T by the unconstrained exact M-step.
A pseudo-count of 1e-6 on every bin lets the constrained maximum put mass where the current fit has none (lesson of
v3). The pinned value is checked at the end ("attained"). drop = ll_free - ll_constrained; the rule asks >= 3.0.

usage: python profile_v4.py free OUT WORKERS hidden_1 ...
       python profile_v4.py con  OUT WORKERS TOL_MEAN TOL_SD hidden_1 ... [--only file:quantity:side ...]
       (quantity: mean_encamped, mean_travelling, sd_encamped)
"""
import copy
import json
import math
import os
import pickle
import shutil
import sys
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393545"
KEYS = ("mean_encamped", "mean_travelling", "sd_encamped")


def _setup():
    os.environ["NUMBA_NUM_THREADS"] = "1"
    sys.path.insert(0, str(TASK / "solution"))
    import estimate as O
    return O


def _load(O, name):
    tmp = Path(tempfile.mkdtemp(prefix="pv4_"))
    shutil.copy(TASK / "tests" / "data" / name / "hidden_records.csv", tmp / "records.csv")
    out = O.load(str(tmp))
    shutil.rmtree(tmp)
    return out


def _mus(O, A, h):
    d = np.arange(O.DMAX + 1, dtype=float)
    return [np.array([d @ (A[s][k] @ h[s]) for k in range(len(O.THETA))]) for s in range(2)]


def _value(O, A, h, w, key):
    muE, muT = _mus(O, A, h)
    if key == "mean_encamped":
        return float(w @ muE)
    if key == "mean_travelling":
        return float(w @ muT)
    mE = w @ muE
    return math.sqrt(max(w @ muE ** 2 - mE ** 2, 0.0))


def _root(f, lo, hi):
    from scipy.optimize import brentq
    return brentq(f, lo, hi, xtol=1e-14, rtol=1e-13, maxiter=300)


def w_step_linear(Ak, mu, t):
    """max sum Ak log w  s.t. sum w = 1, sum w (mu - t) = 0:  w = Ak / (n + eta (mu - t))."""
    n = Ak.sum()
    a = mu - t
    Akp = Ak + 1e-9
    lo = max([-(n) / ai for ai in a if ai > 0] + [-1e12]) + 1e-9
    hi = min([-(n) / ai for ai in a if ai < 0] + [1e12]) - 1e-9
    f = lambda eta: float(np.sum(Akp * a / (n + eta * a)))
    eta = _root(f, lo * (1 - 1e-12) if lo < 0 else lo, hi)
    w = Akp / (n + eta * a)
    return w / w.sum()


def h_step_linear(m, gstart, G, t):
    """max sum m log h - (stationary-start term, linearised by g) s.t. sum h = 1, sum h (G - t) = 0:
    h = m / (kappa + g + eta (G - t)) with kappa by bisection for each eta and eta by root finding."""
    a = G - t
    mm = m + 1e-6

    def h_of(eta):
        base = gstart + eta * a
        bmin = base.min()
        lo, hi = -bmin + max(1e-12, 1e-12 * abs(bmin)), mm.sum() + abs(bmin) + 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if np.sum(mm / (mid + base)) > 1.0:
                lo = mid
            else:
                hi = mid
        hh = mm / (0.5 * (lo + hi) + base)
        return hh / hh.sum()
    f = lambda eta: float(h_of(eta) @ a)
    lo, hi = -1.0, 1.0
    while f(lo) * f(hi) > 0 and hi < 1e9:
        lo, hi = lo * 4, hi * 4
    return h_of(_root(f, lo, hi))


def con_mstep_mean(O, A, c, h, w, m, Ak, s_con, t):
    muE, muT = _mus(O, A, h)
    mu = muE if s_con == 0 else muT
    w = w_step_linear(Ak, mu, t)
    h = [x.copy() for x in h]
    for _ in range(60):                         # fixed point in the stationary-start normalisers M_k
        M = c[0] @ h[0] + c[1] @ h[1]
        for s in range(2):
            g = (Ak / M) @ c[s]
            if s == s_con:
                h[s] = h_step_linear(m[s], g, w @ c[s], t)
            else:
                h[s] = O.mstep_base(m, Ak, c, h)[s]
        if np.max(np.abs((c[0] @ h[0] + c[1] @ h[1]) / M - 1)) < 1e-10:
            break
    return h, w


def con_mstep_sd(O, A, c, h, w, m, Ak, t):
    from scipy.optimize import minimize
    muE, _ = _mus(O, A, h)
    v = t * t
    # w-step: max sum Ak log w, sum w = 1, sum w muE^2 - (sum w muE)^2 = v
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones_like(x)},
            {"type": "eq", "fun": lambda x: x @ muE ** 2 - (x @ muE) ** 2 - v,
             "jac": lambda x: muE ** 2 - 2 * (x @ muE) * muE}]
    Akp = Ak + 1e-9
    r = minimize(lambda x: -float(Akp @ np.log(np.maximum(x, 1e-300))), w, jac=lambda x: -Akp / np.maximum(x, 1e-300),
                 bounds=[(1e-12, 1.0)] * len(w), constraints=cons, method="SLSQP",
                 options={"maxiter": 500, "ftol": 1e-14})
    w = np.maximum(r.x, 1e-12)
    w /= w.sum()
    # h-step for the encamped histogram (quadratic constraint), travelling histogram unconstrained
    hE0 = h[0].copy()
    mE = m[0] + 1e-6
    hT = h[1]

    def obj(x):
        M = c[0] @ x + c[1] @ hT
        val = mE @ np.log(np.maximum(x, 1e-300)) - Ak @ np.log(M)
        grad = mE / np.maximum(x, 1e-300) - (Ak / M) @ c[0]
        return -val, -grad
    CE = c[0]

    def sd_con(x):
        mu = CE @ x
        return w @ mu ** 2 - (w @ mu) ** 2 - v

    def sd_jac(x):
        mu = CE @ x
        return (2 * w * mu) @ CE - 2 * (w @ mu) * (w @ CE)
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones_like(x)},
            {"type": "eq", "fun": sd_con, "jac": sd_jac}]
    r = minimize(obj, hE0, jac=True, bounds=[(1e-12, 1.0)] * len(hE0), constraints=cons, method="SLSQP",
                 options={"maxiter": 300, "ftol": 1e-13})
    hE = np.maximum(r.x, 1e-12)
    hE /= hE.sum()
    h = [hE, hT]
    h = [hE, O.mstep_base(m, Ak, c, h)[1]]
    return h, w


def _tilt_root(base_fn, value_fn, target):
    """eta with value_fn(base_fn(eta)) = target: scan a two-sided log grid of eta, refine the sign change nearest
    eta = 0 by Brent's method; if no grid point brackets the target, return the closest attainable point (the
    caller's ramp and the final 'attained' check handle the rest)."""
    from scipy.optimize import brentq

    def f(eta):
        try:
            v = value_fn(base_fn(eta))
            return v - target if np.isfinite(v) else np.nan
        except (FloatingPointError, ValueError, ZeroDivisionError):
            return np.nan
    mags = np.logspace(-8, 6, 57)
    etas = np.concatenate([-mags[::-1], [0.0], mags])
    vals = np.array([f(e) for e in etas])
    i0 = len(mags)
    best = None
    for i in range(len(etas) - 1):
        a, b = vals[i], vals[i + 1]
        if np.isfinite(a) and np.isfinite(b) and a * b <= 0:
            dist = min(abs(i - i0), abs(i + 1 - i0))
            if best is None or dist < best[0]:
                best = (dist, i)
    if best is not None:
        i = best[1]
        return base_fn(brentq(f, etas[i], etas[i + 1], xtol=1e-15, rtol=1e-12, maxiter=300))
    ok = np.isfinite(vals)
    return base_fn(etas[ok][np.argmin(np.abs(vals[ok]))])


def _tilt_root_strict(base_fn, value_fn, target):
    """Like _tilt_root, but returns None (instead of the closest point) when no grid interval brackets the target."""
    from scipy.optimize import brentq

    def f(eta):
        try:
            val = value_fn(base_fn(eta))
            return val - target if np.isfinite(val) else np.nan
        except (FloatingPointError, ValueError, ZeroDivisionError):
            return np.nan
    mags = np.logspace(-8, 4, 49)
    etas = np.concatenate([-mags[::-1], [0.0], mags])
    vals = np.array([f(e) for e in etas])
    i0 = len(mags)
    best = None
    for i in range(len(etas) - 1):
        a, b = vals[i], vals[i + 1]
        if np.isfinite(a) and np.isfinite(b) and a * b <= 0:
            dist = min(abs(i - i0), abs(i + 1 - i0))
            if best is None or dist < best[0]:
                best = (dist, i)
    if best is None:
        return None
    i = best[1]
    return base_fn(brentq(f, etas[i], etas[i + 1], xtol=1e-15, rtol=1e-12, maxiter=300))


def con_mstep_sd_fast(O, A, c, h, w, m, Ak, t):
    """ECM step with the SD pinned at t: each block (w, then h_E) maximises its complete-data objective with the
    quadratic SD constraint linearised at the current point (closed-form tilt), the multiplier root-found on the
    exact SD so the constraint holds exactly after every step; h_T by the unconstrained exact M-step."""
    n = Ak.sum()
    Akp = Ak + 1e-9
    muE, _ = _mus(O, A, h)

    # w-step: grad of sd^2 in w is muE^2 - 2 mean muE
    # w-block: max sum Ak log w s.t. sum w = 1 and the exact quadratic SD constraint (9 variables, SLSQP)
    from scipy.optimize import minimize
    v = t * t
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones_like(x)},
            {"type": "eq", "fun": lambda x: x @ muE ** 2 - (x @ muE) ** 2 - v,
             "jac": lambda x: muE ** 2 - 2 * (x @ muE) * muE}]
    r = minimize(lambda x: -float(Akp @ np.log(np.maximum(x, 1e-300))), np.maximum(w, 1e-6),
                 jac=lambda x: -Akp / np.maximum(x, 1e-300), bounds=[(1e-12, 1.0)] * len(w), constraints=cons,
                 method="SLSQP", options={"maxiter": 500, "ftol": 1e-14})
    sd_w = lambda ww: math.sqrt(max(ww @ muE ** 2 - (ww @ muE) ** 2, 0.0))
    if r.success and abs(sd_w(r.x / r.x.sum()) / t - 1) < 1e-6:
        w = np.maximum(r.x, 1e-12)
        w /= w.sum()
    # h_E-step: grad of sd^2 in h_E is sum_k w_k (2 mu_k - 2 mean) c_E[k]
    CE = c[0]
    mu = CE @ h[0]
    G = (w * 2 * (mu - w @ mu)) @ CE
    M = c[0] @ h[0] + c[1] @ h[1]
    gstart = (Ak / M) @ c[0]
    mE = m[0] + 1e-6

    def h_of(eta):
        base = gstart + eta * (G - G @ h[0])
        bmin = base.min()
        lo, hi = -bmin + max(1e-12, 1e-12 * abs(bmin)), mE.sum() + abs(bmin) + 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if np.sum(mE / (mid + base)) > 1.0:
                lo = mid
            else:
                hi = mid
        hh = mE / (0.5 * (lo + hi) + base)
        return hh / hh.sum()

    def sd_h(hE):
        mu_ = CE @ hE
        return math.sqrt(max(w @ mu_ ** 2 - (w @ mu_) ** 2, 0.0))
    hE = _tilt_root_strict(h_of, sd_h, t)
    if hE is None:                               # no bracket: keep h_E (the w-block already pinned the SD)
        hE = h[0]
    h = [hE, h[1]]
    h = [hE, O.mstep_base(m, Ak, c, h)[1]]
    return h, w


def strict_loop(O, em, h, w, A, c, off, mstep, max_iter=4000, min_iter=10):
    old = -np.inf
    for it in range(max_iter):
        ll, Ak, m, occ = O.frailty_estep(em, h, w, A, off)
        h, w = mstep(h, w, m, Ak)
        em.mstep(occ)
        if it > min_iter and ll - old < float(os.environ.get("PROFILE_GAIN", "1e-2")):
            break
        old = ll
    ll, *_ = O.frailty_estep(em, h, w, A, off)
    return h, w, em, ll, it


def free_job(name):
    O = _setup()
    Z, AB, MS, off = _load(O, name)
    t0 = time.time()
    h, w, em, _ = O.fit(Z, AB, MS, off)
    A, c = O.base_maps()
    n = len(off) - 1
    h, w, em, ll, it = strict_loop(O, em, h, w, A, c, off, lambda h_, w_, m, Ak: (O.mstep_base(m, Ak, c, h_), Ak / n))
    with open(HERE / "logs" / f"pv4_state_{name}.pkl", "wb") as fh:
        pickle.dump({"h": h, "w": w, "em": em, "ll": ll}, fh)
    return {"file": name, "which": "free", "ll": ll, "iters": it, "est": O.summarise(h, w, em),
            "sec": round(time.time() - t0, 1)}


def con_job(args):
    """One constrained fit; a failure is recorded (never hidden) instead of stopping the whole pool."""
    try:
        return _con_job(args)
    except Exception as exc:                      # recorded in the output file
        name, key, side, tol = args
        return {"file": name, "which": key, "side": side, "tol": tol, "error": repr(exc), "drop": float("nan"),
                "attained": False}


def _con_job(args):
    name, key, side, tol = args
    O = _setup()
    Z, AB, MS, off = _load(O, name)
    with open(HERE / "logs" / f"pv4_state_{name}.pkl", "rb") as fh:
        free = pickle.load(fh)
    em = copy.deepcopy(free["em"])
    em.Z, em.AB, em.MS, em.off = Z, AB, MS, off
    truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())[name]
    t = truth[key] * (1 + side * tol)
    A, c = O.base_maps()
    if key == "sd_encamped":
        # ramp the pinned SD from the free fit's value to t over the first 20 iterations (each linearised step
        # then only has to move it a little), then hold it at t
        t0_sd = _value(O, A, free["h"], free["w"], key)
        step = {"i": 0}

        def mstep(h_, w_, m, Ak):
            step["i"] += 1
            ti = t0_sd + (t - t0_sd) * min(1.0, step["i"] / 20.0)
            return con_mstep_sd_fast(O, A, c, h_, w_, m, Ak, ti)
    else:
        s_con = 0 if key == "mean_encamped" else 1
        mstep = lambda h_, w_, m, Ak: con_mstep_mean(O, A, c, h_, w_, m, Ak, s_con, t)
    t0 = time.time()
    h, w, em, ll, it = strict_loop(O, em, [x.copy() for x in free["h"]], free["w"].copy(), A, c, off, mstep,
                                   min_iter=25 if key == "sd_encamped" else 10)
    got = _value(O, A, h, w, key)
    return {"file": name, "which": key, "side": side, "tol": tol, "target": t, "got": got,
            "attained": abs(got / t - 1) < 1e-4, "ll": ll, "drop": free["ll"] - ll, "iters": it,
            "est": O.summarise(h, w, em), "sec": round(time.time() - t0, 1)}


def main():
    mode, out, workers = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    if mode == "free":
        jobs, fn = sys.argv[4:], free_job
    else:
        tol = {"mean": float(sys.argv[4]), "sd": float(sys.argv[5])}
        rest = sys.argv[6:]
        only = None
        if "--only" in rest:
            only = set(rest[rest.index("--only") + 1:])
            rest = rest[:rest.index("--only")]
        jobs = [(f, k, side, tol["sd" if k.startswith("sd") else "mean"]) for f in rest for k in KEYS
                for side in (-1, 1) if only is None or f"{f}:{k}:{side}" in only]
        fn = con_job
    with get_context("spawn").Pool(workers) as pool:
        for rec in pool.imap_unordered(fn, jobs):
            print(json.dumps(rec), flush=True)
            with open(out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
