"""Generator of every dataset of the task and of the ground truth (not run by the tests; pytest runs only
test_state.py). Reproduces environment/data/dataset_<k>/ and tests/data/hidden_<k>/ byte for byte inside the
verifier image:  python3 /tests/generate_data.py <task_dir>

Model. One molecule per dataset, held at constant force f (pN) in each trajectory. Its state is the extension x (nm)
and, while x lies in the branch interval (xl, xr), the path p in {1, 2} it is on; for x <= xl and x >= xr there is one
common segment. On the common segments x diffuses in U = G0(x) - f x / kT, on path p in U = Gp(x) - f x / kT
(kT = 4.11 pN nm), with the same diffusivity D(x) (nm^2/ms) everywhere: on every segment the density obeys
dp/dt = d/dx [ D (dp/dx + p dU/dx) ]; at xl and xr, Gp = G0, the density divided by exp(-U) is continuous and the
probability flux is conserved. Each trajectory starts from the stationary law (density prop. to exp(-U) on every
segment) and is recorded every dt ms as y = x + e, e i.i.d. N(0, sigma^2).

Exact sampling. The graph diffusion is replaced by its reversible finite-volume chain on cells of 0.0325 nm over
[-12, 40] nm (one cell per centre on the common segments, one per path inside the branch interval; edge rates
D h^-2 exp(-+(U_j - U_i) / 2)), whose transition matrix over dt is expm(Q dt); a uniform position inside the cell is
added.

Ground truth (nothing is fitted). The mean first-passage times at the target force from x = a to x = b and from b
to a (a <= xl, b >= xr: both on common segments), by exact sparse linear solves on the same kind of chain with cells
of 0.0125 nm; the solve at 0.025 nm agrees to the relative difference recorded in the evidence (Richardson check).
"""
import json
import math
import sys
from pathlib import Path

import numba as nb
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.interpolate import CubicSpline
from scipy.linalg import expm

KT = 4.11
XLO, XHI = -12.0, 40.0
H_SIM, H_TRUTH = 0.0325, 0.0125
L = math.log

# G0: clamped cubic spline through control points (cx, cu) of the potential at f_ref, quadratic walls 2 kT/nm^2
# beyond the first and last points. Path p: inside (xl, xr) a clamped cubic spline through (xl, G0), the interior
# points (px, pu) and (xr, G0), with the slopes of G0 at both ends. ln D = ln D0 + Gaussian bumps.
SPECS = {
    # path 1: inner transition state then a low intermediate region; path 2: low up to an outer transition state
    "dataset_1": dict(cx=[-4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24],
                      cu=[8, 2.2, 0, 1.5, 2.0, 2.0, 2.0, 2.0, 1.8, 1.2, 0.5, 0.3, 0.8, 2.4, 5.6], f_ref=14.0, xl=1.0, xr=15.5,
                      p1x=[2.4, 3.6, 5.0, 7.0, 9.5, 12.0, 14.0], p1u=[2.6, 4.2, 2.6, 1.1, 1.2, 1.4, 1.1],
                      p2x=[2.5, 4.5, 6.8, 9.2, 11.0, 12.8, 14.3], p2u=[1.4, 1.5, 1.2, 2.6, 4.2, 2.6, 1.2],
                      D=(9.0, []), forces=[13.4, 13.7, 14.0, 14.3, 14.6], dt=[0.05] * 5, nobs=[60000] * 5,
                      sigma=1.0, target=12.6, a=0.0, b=18.0, seed=3934921),
    "dataset_2": dict(cx=[-4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
                      cu=[8, 2.4, 0, 1.6, 2.0, 2.0, 1.8, 1.2, 0.5, 0.3, 0.9, 2.6, 6.0], f_ref=12.0, xl=1.0, xr=12.5,
                      p1x=[2.4, 3.4, 4.6, 6.5, 8.5, 10.5, 11.6], p1u=[2.7, 4.0, 2.5, 1.0, 0.9, 0.9, 0.7],
                      p2x=[2.4, 4.0, 6.0, 7.8, 9.2, 10.6, 11.7], p2u=[1.3, 1.2, 1.3, 2.7, 4.0, 2.3, 0.8],
                      D=(11.0, [(L(0.5), 8.0, 3.0)]), forces=[11.4, 11.7, 12.0, 12.3], dt=[0.04] * 4, nobs=[70000] * 4,
                      sigma=0.8, target=13.1, a=0.5, b=14.0, seed=3934922),
    "dataset_3": dict(cx=[-4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22],
                      cu=[8, 2.0, 0, 1.6, 2.0, 2.0, 2.0, 1.8, 1.2, 0.4, 0.2, 0.7, 2.2, 5.6], f_ref=15.0, xl=1.2, xr=13.8,
                      p1x=[2.4, 3.5, 4.8, 6.8, 9.0, 11.0, 12.8], p1u=[2.6, 4.0, 2.2, 0.9, 1.3, 1.0, 0.6],
                      p2x=[2.6, 4.4, 6.4, 8.4, 10.0, 11.6, 12.9], p2u=[1.5, 1.3, 1.4, 2.8, 4.1, 2.2, 0.8],
                      D=(8.0, [(L(0.6), 4.0, 2.5)]), forces=[14.4, 14.7, 15.0, 15.3, 15.6], dt=[0.06] * 5, nobs=[50000] * 5,
                      sigma=1.2, target=13.6, a=0.0, b=15.0, seed=3934923),
    "hidden_1": dict(cx=[-4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24],
                     cu=[8, 2.4, 0, 1.5, 2.0, 2.0, 2.0, 2.0, 1.8, 1.1, 0.4, 0.2, 0.8, 2.4, 5.6], f_ref=13.0, xl=1.0, xr=15.5,
                     p1x=[2.4, 3.5, 4.9, 7.0, 9.5, 12.0, 14.0], p1u=[2.5, 4.1, 2.5, 1.0, 1.2, 1.3, 1.0],
                     p2x=[2.5, 4.5, 6.8, 9.2, 11.2, 12.9, 14.3], p2u=[1.3, 1.4, 1.2, 2.7, 4.2, 2.5, 1.1],
                     D=(10.0, []), forces=[12.4, 12.7, 13.0, 13.3, 13.6], dt=[0.05] * 5, nobs=[60000] * 5,
                     sigma=0.9, target=11.6, a=0.0, b=18.0, seed=3934931),
    # target above the range: the outer-transition-state path takes over
    "hidden_2": dict(cx=[-4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24],
                     cu=[8, 2.2, 0, 1.5, 2.0, 2.0, 2.0, 2.0, 1.8, 1.2, 0.5, 0.3, 0.8, 2.4, 5.6], f_ref=14.0, xl=1.0, xr=15.5,
                     p1x=[2.4, 3.4, 4.8, 7.0, 9.5, 12.0, 14.0], p1u=[2.8, 4.4, 2.8, 1.3, 1.3, 1.4, 1.1],
                     p2x=[2.5, 4.5, 6.8, 9.0, 10.8, 12.6, 14.2], p2u=[1.4, 1.6, 1.4, 2.6, 4.0, 2.6, 1.2],
                     D=(10.0, [(L(0.5), 10.8, 2.5)]), forces=[13.4, 13.7, 14.0, 14.3, 14.6], dt=[0.05] * 5, nobs=[60000] * 5,
                     sigma=0.8, target=15.3, a=0.5, b=18.0, seed=3934932),
    "hidden_3": dict(cx=[-4, -2, 0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5],
                     cu=[8, 2.0, 0, 1.6, 2.0, 2.0, 1.9, 1.0, 0.3, 0.6, 2.4, 6.0], f_ref=13.5, xl=1.2, xr=14.0,
                     p1x=[2.4, 3.7, 5.2, 7.3, 9.6, 11.8, 13.2], p1u=[2.4, 3.8, 2.2, 0.9, 1.1, 0.8, 0.5],
                     p2x=[2.6, 4.6, 6.6, 8.8, 10.4, 12.0, 13.3], p2u=[1.4, 1.3, 1.3, 2.5, 3.9, 2.1, 0.6],
                     D=(9.0, [(L(1.8), 6.0, 3.5)]), forces=[12.9, 13.1, 13.3, 13.5, 13.7, 13.9], dt=[0.08] * 6, nobs=[40000] * 6,
                     sigma=1.2, target=12.2, a=-0.5, b=16.0, seed=3934933),
    # shorter construct at lower force, two sampling intervals
    "hidden_4": dict(cx=[-4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18],
                     cu=[8, 2.2, 0, 1.6, 2.0, 1.9, 1.7, 0.9, 0.2, 0.8, 2.6, 6.0], f_ref=10.0, xl=1.0, xr=10.5,
                     p1x=[2.2, 3.2, 4.4, 6.0, 7.8, 9.0, 9.8], p1u=[2.6, 3.9, 2.4, 1.1, 1.0, 0.8, 0.5],
                     p2x=[2.3, 3.8, 5.4, 6.8, 8.0, 9.1, 9.9], p2u=[1.4, 1.3, 1.5, 2.6, 3.8, 2.1, 0.6],
                     D=(7.0, [(L(0.5), 8.0, 2.5)]), forces=[9.4, 9.8, 10.2, 10.6], dt=[0.05, 0.08, 0.05, 0.08],
                     nobs=[70000, 45000, 70000, 45000], sigma=0.7, target=8.6, a=0.5, b=12.0, seed=3934934),
    "hidden_5": dict(cx=[-4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24],
                     cu=[8, 2.4, 0, 1.4, 2.0, 2.0, 2.0, 2.0, 1.7, 1.1, 0.5, 0.3, 0.9, 2.5, 5.6], f_ref=14.5, xl=1.0, xr=15.5,
                     p1x=[2.3, 3.6, 5.1, 7.2, 9.6, 12.0, 14.0], p1u=[2.7, 4.3, 2.4, 0.9, 1.1, 1.3, 1.0],
                     p2x=[2.5, 4.6, 7.0, 9.3, 11.2, 12.9, 14.3], p2u=[1.2, 1.3, 1.1, 2.4, 4.1, 2.5, 1.1],
                     D=(11.0, [(L(0.6), 3.6, 2.0)]), forces=[13.9, 14.2, 14.5, 14.8, 15.1], dt=[0.05] * 5, nobs=[60000] * 5,
                     sigma=1.1, target=13.0, a=0.0, b=18.0, seed=3934935),
}


def landscape(cx, cu, f_ref, wall_k=2.0):
    cx = np.asarray(cx, float); cu = np.asarray(cu, float)
    cs = CubicSpline(cx, cu, bc_type="clamped")
    lo, hi = cx[0], cx[-1]

    def G0(x):
        x = np.asarray(x, float)
        u = cs(np.clip(x, lo, hi))
        u = np.where(x < lo, cu[0] + wall_k * (x - lo) ** 2, u)
        u = np.where(x > hi, cu[-1] + wall_k * (x - hi) ** 2, u)
        return u + f_ref * x / KT
    return G0


def path_profile(G0, xl, xr, px, pu, f_ref):
    eps = 1e-5
    slope = lambda x: (G0(x + eps) - G0(x - eps)) / (2 * eps) - f_ref / KT
    xs = np.concatenate([[xl], px, [xr]])
    us = np.concatenate([[G0(xl) - f_ref * xl / KT], pu, [G0(xr) - f_ref * xr / KT]])
    cs = CubicSpline(xs, us, bc_type=((1, float(slope(xl))), (1, float(slope(xr)))))

    def G(x):
        x = np.asarray(x, float)
        return np.where((x > xl) & (x < xr), cs(np.clip(x, xl, xr)) + f_ref * x / KT, G0(x))
    return G


def log_d(base, bumps):
    def f(x):
        x = np.asarray(x, float)
        out = np.full_like(x, math.log(base))
        for a, c, w in bumps:
            out = out + a * np.exp(-(x - c) ** 2 / (2 * w * w))
        return out
    return f


def model(name):
    s = SPECS[name]
    G0 = landscape(s["cx"], s["cu"], s["f_ref"])
    G1 = path_profile(G0, s["xl"], s["xr"], s["p1x"], s["p1u"], s["f_ref"])
    G2 = path_profile(G0, s["xl"], s["xr"], s["p2x"], s["p2u"], s["f_ref"])
    return G0, G1, G2, log_d(*s["D"])


def build_graph(lo, hi, h, xl, xr):
    n = int(round((hi - lo) / h))
    h = (hi - lo) / n
    xc = lo + h * (np.arange(n) + 0.5)
    xs, lab, idx = [], [], {}
    for k, x in enumerate(xc):
        for m in ((1, 2) if xl < x < xr else (0,)):
            idx[(k, m)] = len(xs); xs.append(x); lab.append(m)
    ei, ej, xe = [], [], []
    for k in range(n - 1):
        ma = (1, 2) if xl < xc[k] < xr else (0,)
        mb = (1, 2) if xl < xc[k + 1] < xr else (0,)
        for a in ma:
            for b in mb:
                if a == b or a == 0 or b == 0:
                    ei.append(idx[(k, a)]); ej.append(idx[(k + 1, b)]); xe.append(0.5 * (xc[k] + xc[k + 1]))
    return np.array(xs), np.array(lab), np.array(ei), np.array(ej), np.array(xe), h


def chain(name, force, h):
    s = SPECS[name]
    G0, G1, G2, logD = model(name)
    xs, lab, ei, ej, xe, h = build_graph(XLO, XHI, h, s["xl"], s["xr"])
    U = np.where(lab == 0, G0(xs), np.where(lab == 1, G1(xs), G2(xs))) - force * xs / KT
    a = np.exp(logD(xe)) / h ** 2
    dU = U[ej] - U[ei]
    n = len(xs)
    Q = sp.coo_matrix((np.concatenate([a * np.exp(-dU / 2), a * np.exp(dU / 2)]),
                       (np.concatenate([ei, ej]), np.concatenate([ej, ei]))), shape=(n, n)).tocsr()
    Q = (Q - sp.diags(np.asarray(Q.sum(1)).ravel())).tocsc()
    return xs, lab, U, Q, h


@nb.njit(cache=False)
def _walk(cum, s, u):
    n = cum.shape[1]
    out = np.empty(len(u), np.int64)
    for k in range(len(u)):
        out[k] = s
        lo, hi = 0, n - 1
        row = cum[s]
        r = u[k]
        while lo < hi:
            m = (lo + hi) // 2
            if row[m] < r:
                lo = m + 1
            else:
                hi = m
        s = lo
    return out


def simulate(name, seed):
    """Observed traces of every trajectory of a spec (list of float arrays)."""
    s = SPECS[name]
    rng = np.random.default_rng(seed)
    out = []
    for f, dt, n in zip(s["forces"], s["dt"], s["nobs"]):
        xs, lab, U, Q, h = chain(name, f, H_SIM)
        P = np.clip(expm(Q.toarray() * dt), 0.0, None)
        cum = np.cumsum(P / P.sum(1, keepdims=True), 1); cum[:, -1] = 1.0
        pi = np.exp(-(U - U.min())); pi /= pi.sum()
        s0 = min(int(np.searchsorted(np.cumsum(pi), rng.random())), len(xs) - 1)
        idx = _walk(cum, s0, rng.random(n))
        x = xs[idx] + (rng.random(n) - 0.5) * h
        out.append(np.round(x + s["sigma"] * rng.standard_normal(n), 4))
    return out


def mfpts(name, force, h=H_TRUTH):
    s = SPECS[name]
    xs, lab, U, Q, h = chain(name, force, h)
    ia = int(np.argmin(np.where(lab == 0, abs(xs - s["a"]), np.inf)))
    ib = int(np.argmin(np.where(lab == 0, abs(xs - s["b"]), np.inf)))
    out = []
    n = len(xs)
    for st, tg in ((ia, ib), (ib, ia)):
        keep = np.delete(np.arange(n), tg)
        T = spl.spsolve(Q[keep][:, keep].tocsc(), -np.ones(n - 1))
        out.append(float(T[st if st < tg else st - 1]))
    return out


def truth(name):
    t_ab, t_ba = mfpts(name, SPECS[name]["target"])
    return {"tau_ab_ms": t_ab, "tau_ba_ms": t_ba}


def write(name, traces, out_dir, prefix=""):
    s = SPECS[name]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{prefix}trajectories.csv", "w", newline="\n") as fh:
        fh.write("trajectory,force_pN,interval_ms,samples\n")
        for k, (f, dt, y) in enumerate(zip(s["forces"], s["dt"], traces), 1):
            fh.write(f"{k},{f:.2f},{dt:.3f},{len(y)}\n")
    with open(out_dir / f"{prefix}traces.csv", "w", newline="\n") as fh:
        fh.write("trajectory,extension_nm\n")
        for k, y in enumerate(traces, 1):
            fh.write("".join(f"{k},{v:.4f}\n" for v in y))
    with open(out_dir / f"{prefix}query.json", "w", newline="\n") as fh:
        json.dump({"force_pN": s["target"], "a_nm": s["a"], "b_nm": s["b"],
                   "branch_start_nm": s["xl"], "branch_end_nm": s["xr"]}, fh, indent=1)
        fh.write("\n")


DEV = ["dataset_1", "dataset_2", "dataset_3"]
HIDDEN = ["hidden_1", "hidden_2", "hidden_3", "hidden_4", "hidden_5"]


def main(task_dir):
    task = Path(task_dir)
    for name in DEV:
        write(name, simulate(name, SPECS[name]["seed"]), task / "environment" / "data" / name)
    gt = {}
    for name in HIDDEN:
        write(name, simulate(name, SPECS[name]["seed"]), task / "tests" / "data" / name, prefix="hidden_")
        gt[name] = truth(name)
    with open(task / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        json.dump(gt, fh, indent=1, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
