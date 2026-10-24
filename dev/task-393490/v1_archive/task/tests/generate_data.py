"""Generator of every dataset of the task and of the ground truth (not run by the tests; pytest runs only
test_state.py). Reproduces environment/data/dataset_<k>/ and tests/data/hidden_<k>/ byte for byte inside the
verifier image:  python3 /tests/generate_data.py <task_dir>

Model. One molecule per dataset, held at constant force f (pN) in each trajectory. Its extension x (nm) follows
the overdamped (Smoluchowski) diffusion whose density p(x, t) obeys
    dp/dt = d/dx [ D(x) ( dp/dx + p dU_f/dx ) ],   U_f(x) = G0(x) - f x / kT,   kT = 4.11 pN nm,
with G0 (in kT) and D (nm^2/ms) the same for every trajectory of the dataset. Each trajectory starts from the
stationary density, which is proportional to exp(-U_f), and is recorded every dt ms as y = x + e, e i.i.d.
N(0, sigma^2).

Exact sampling. x is replaced by its reversible finite-volume chain on 1600 cells of 0.0325 nm over
[-12, 40] nm (rates D_{i+1/2} / h^2 exp(-+(U_{i+1} - U_i) / 2)), whose transition matrix over dt is expm(Q dt);
a uniform position inside the cell is added. The chain's mean first-passage times agree with the closed form
below to better than 1e-4 relative (fine_chain_check, recorded in the evidence).

Ground truth (nothing is fitted). The mean first-passage times at the target force f*, from x = a to x = b and
from b to a (a < b), of the diffusion above (reflecting walls far out at -15 and 45 nm):
    T_ab = int_a^b e^{U(y)} / D(y) int_{-15}^{y} e^{-U(z)} dz dy,
    T_ba = int_a^b e^{U(y)} / D(y) int_{y}^{45} e^{-U(z)} dz dy,     U = U_{f*},
by the trapezoidal rule on 200001 points.
"""
import json
import math
import sys
from pathlib import Path

import numba as nb
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import expm

KT = 4.11
XLO, XHI, NFINE = -12.0, 40.0, 1600

# G0 is given through the potential at a reference force f_ref, a clamped cubic spline through control points
# (cx, cu), continued by quadratic walls 2 kT/nm^2 beyond the first and last points. ln D = ln D0 plus Gaussian
# bumps (amplitude, centre, width). forces / dt / nobs per trajectory.
L = math.log
SPECS = {
    "dataset_1": dict(cx=[-4, -2, 0, 2, 4, 6.5, 9, 11.5, 14, 16.5, 19, 21.5, 24],
                      cu=[8, 2.2, 0, 1.6, 3.3, 2.1, 1.4, 1.7, 1.1, 0.3, 0.4, 2.0, 5.5], f_ref=14.0,
                      D=(9.0, [(L(0.35), 11.5, 3.0)]), forces=[13.4, 13.7, 14.0, 14.3, 14.6], dt=[0.05] * 5,
                      nobs=[60000] * 5, sigma=1.0, target=12.4, a=0.0, b=18.0, seed=3934901),
    "dataset_2": dict(cx=[-4, -2, 0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5],
                      cu=[8, 2.4, 0, 2.0, 3.6, 3.2, 1.9, 0.5, 0.2, 0.9, 2.6, 6.0], f_ref=12.0,
                      D=(12.0, [(L(0.4), 14.0, 4.0)]), forces=[11.4, 11.7, 12.0, 12.3], dt=[0.04] * 4,
                      nobs=[70000] * 4, sigma=0.8, target=13.2, a=0.5, b=14.0, seed=3934902),
    "dataset_3": dict(cx=[-4, -2, 0, 2, 4.5, 7, 9.5, 12, 14.5, 17, 19.5, 22],
                      cu=[8, 2.0, 0, 1.7, 3.0, 1.6, 1.9, 1.2, 0.2, 0.6, 2.2, 5.6], f_ref=15.0,
                      D=(8.0, [(L(0.45), 9.5, 2.5)]), forces=[14.4, 14.7, 15.0, 15.3, 15.6], dt=[0.06] * 5,
                      nobs=[50000] * 5, sigma=1.2, target=13.6, a=0.0, b=15.0, seed=3934903),
    "hidden_1": dict(cx=[-4, -2, 0, 2, 4, 6.5, 9, 11.5, 14, 16.5, 19, 21.5, 24],
                     cu=[8, 2.4, 0, 1.7, 3.1, 2.0, 1.2, 1.5, 0.9, 0.2, 0.3, 1.9, 5.5], f_ref=13.0,
                     D=(10.0, [(L(0.3), 12.0, 3.0)]), forces=[12.4, 12.7, 13.0, 13.3, 13.6], dt=[0.05] * 5,
                     nobs=[60000] * 5, sigma=0.9, target=11.5, a=0.0, b=18.0, seed=3934911),
    "hidden_2": dict(cx=[-4, -2, 0, 2, 4, 6.5, 9, 11.5, 14, 16.5, 19, 21.5, 24],
                     cu=[8, 2.2, 0, 1.8, 2.8, 2.2, 2.2, 2.9, 1.6, 0.4, 0.3, 1.9, 5.5], f_ref=14.0,
                     D=(10.0, [(L(0.35), 4.0, 2.5)]), forces=[13.4, 13.7, 14.0, 14.3, 14.6], dt=[0.05] * 5,
                     nobs=[60000] * 5, sigma=0.8, target=15.3, a=1.0, b=18.0, seed=3934912),
    "hidden_3": dict(cx=[-4, -2, 0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5],
                     cu=[8, 2.0, 0, 2.0, 2.9, 2.1, 2.4, 1.0, 0.3, 0.6, 2.4, 6.0], f_ref=13.5,
                     D=(9.0, [(L(2.0), 6.0, 3.5), (L(0.5), 11.0, 3.0)]), forces=[12.9, 13.1, 13.3, 13.5, 13.7, 13.9],
                     dt=[0.08] * 6, nobs=[40000] * 6, sigma=1.3, target=12.2, a=-0.5, b=16.0, seed=3934913),
    "hidden_4": dict(cx=[-4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18],
                     cu=[8, 2.2, 0, 1.9, 2.9, 1.7, 1.9, 0.8, 0.2, 0.8, 2.6, 6.0], f_ref=10.0,
                     D=(7.0, [(L(0.4), 7.5, 2.5)]), forces=[9.4, 9.8, 10.2, 10.6], dt=[0.05, 0.08, 0.05, 0.08],
                     nobs=[70000, 45000, 70000, 45000], sigma=0.7, target=8.4, a=0.5, b=12.0, seed=3934914),
    "hidden_5": dict(cx=[-4, -2, 0, 2, 4, 6.5, 9, 11.5, 14, 16.5, 19, 21.5, 24],
                     cu=[8, 2.4, 0, 1.6, 3.2, 1.9, 1.0, 1.6, 1.4, 0.6, 0.3, 2.0, 5.5], f_ref=14.5,
                     D=(11.0, [(L(0.4), 12.5, 3.5)]), forces=[13.9, 14.2, 14.5, 14.8, 15.1], dt=[0.05] * 5,
                     nobs=[60000] * 5, sigma=1.1, target=12.8, a=0.0, b=18.0, seed=3934915),
}
DEV = ["dataset_1", "dataset_2", "dataset_3"]
HIDDEN = ["hidden_1", "hidden_2", "hidden_3", "hidden_4", "hidden_5"]


def landscape(cx, cu, f_ref, wall_k=2.0):
    """G0(x) in kT."""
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


def log_d(base, bumps):
    """ln D(x), D in nm^2/ms."""
    def f(x):
        x = np.asarray(x, float)
        out = np.full_like(x, math.log(base))
        for a, c, w in bumps:
            out = out + a * np.exp(-(x - c) ** 2 / (2 * w * w))
        return out
    return f


def model(name):
    s = SPECS[name]
    return landscape(s["cx"], s["cu"], s["f_ref"]), log_d(*s["D"])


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


def fine_chain(G0, logD, force):
    edges = np.linspace(XLO, XHI, NFINE + 1)
    xc = 0.5 * (edges[1:] + edges[:-1]); h = edges[1] - edges[0]
    U = G0(xc) - force * xc / KT
    a = np.exp(logD(edges[1:-1])) / h ** 2
    dU = np.diff(U)
    Q = np.zeros((NFINE, NFINE)); i = np.arange(NFINE - 1)
    Q[i, i + 1] = a * np.exp(-dU / 2); Q[i + 1, i] = a * np.exp(dU / 2)
    Q[np.arange(NFINE), np.arange(NFINE)] = -Q.sum(1)
    return xc, h, U, Q


def simulate(name, seed):
    """Observed traces of every trajectory of a spec (list of float arrays)."""
    s = SPECS[name]
    G0, logD = model(name)
    rng = np.random.default_rng(seed)
    out = []
    for f, dt, n in zip(s["forces"], s["dt"], s["nobs"]):
        xc, h, U, Q = fine_chain(G0, logD, f)
        P = np.clip(expm(Q * dt), 0.0, None)
        cum = np.cumsum(P / P.sum(1, keepdims=True), 1); cum[:, -1] = 1.0
        pi = np.exp(-(U - U.min())); pi /= pi.sum()
        s0 = min(int(np.searchsorted(np.cumsum(pi), rng.random())), NFINE - 1)
        idx = _walk(cum, s0, rng.random(n))
        x = xc[idx] + (rng.random(n) - 0.5) * h
        out.append(np.round(x + s["sigma"] * rng.standard_normal(n), 4))
    return out


def mfpt(G0, logD, force, a, b, lo=-15.0, hi=45.0, n=200001):
    x = np.linspace(lo, hi, n)
    U = G0(x) - force * x / KT
    m = U.min()
    w = np.exp(-np.minimum(U - m, 700.0))
    cw = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * (x[1] - x[0]))])
    sel = (x >= a) & (x <= b)
    g = np.exp(U[sel] - m - logD(x[sel]))
    return float(np.trapz(g * cw[sel], x[sel])), float(np.trapz(g * (cw[-1] - cw[sel]), x[sel]))


def truth(name):
    s = SPECS[name]
    G0, logD = model(name)
    t_ab, t_ba = mfpt(G0, logD, s["target"], s["a"], s["b"])
    return {"tau_ab_ms": t_ab, "tau_ba_ms": t_ba}


def fine_chain_check(name):
    """Relative difference between the sampling chain's exact MFPTs (linear solve) and the closed form."""
    s = SPECS[name]
    G0, logD = model(name)
    xc, h, U, Q = fine_chain(G0, logD, s["target"])
    ia, ib = int(np.argmin(abs(xc - s["a"]))), int(np.argmin(abs(xc - s["b"])))
    res = []
    for start, stop in ((ia, ib), (ib, ia)):
        keep = np.array([i for i in range(NFINE) if i != stop])
        T = np.linalg.solve(Q[np.ix_(keep, keep)], -np.ones(len(keep)))
        res.append(T[int(np.searchsorted(keep, start))])
    q = mfpt(G0, logD, s["target"], xc[ia], xc[ib])
    return [abs(r / t - 1) for r, t in zip(res, q)]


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
        json.dump({"force_pN": s["target"], "a_nm": s["a"], "b_nm": s["b"]}, fh, indent=1)
        fh.write("\n")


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
