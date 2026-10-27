"""Reference solution of task 394683: far-field arrival-time quantiles of intermittently transported particles.

python3 predict.py --data-dir <DIR> --output <FILE>

Model (instruction.md): particles move along a channel with a velocity that is constant while their unrecorded
internal state is constant; the state is a continuous-time Markov chain on at most three states (generator Q,
started from its stationary law), the velocities are v_k > 0, and Brownian motion with one diffusivity D is
superimposed. Three detectors at L1 < L2 < L3 record each particle's first arrival time; wanted are the 0.1, 0.5
and 0.9 quantiles of the first arrival time at a farther distance L_q.

Method: exact maximum likelihood on the joint law of the three arrival times. By the strong Markov property at the
successive first-passage times (the position is continuous, so the particle starts the next segment exactly at the
previous detector) the joint density of (t1, t2, t3) is
    pi . F_{L1}(t1) . F_{L2 - L1}(t2 - t1) . F_{L3 - L2}(t3 - t2) . 1,
where F_l(t) is the K x K matrix of state-resolved first-passage densities over a distance l: entry (i, j) is the
density of the first-passage time with arrival in state j, started in state i. Its Laplace transform is
Psi_l(s) = W exp(-Theta l) W^-1 with (D theta^2 I + theta V + Q - s I) w = 0 and the K roots with Re theta > 0
(backward equation D u'' + V u' + (Q - s I) u = 0, u(l) = I, bounded as x -> -inf); the densities are obtained on a
time grid by the Euler inversion algorithm (Abate & Whitt 1995) and interpolated (log-density, linear in t) at the
observed segment times. Three states are always fitted (a two-state chain is a member of that class: a third state
of vanishing stationary weight or a repeated velocity); no model selection is used. The fit is restarted Nelder-Mead over the
velocities, the log-rates and log D, run to convergence from a moment-based start (two states), then three states
from that fit (converge: restarts from the best point until a restart no longer improves the likelihood). The
quantiles at L_q are then read off the fitted model's distribution function by bisection.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse            # noqa: E402
import json                # noqa: E402
import time                # noqa: E402
from math import comb      # noqa: E402

import numpy as np         # noqa: E402
from scipy.optimize import minimize   # noqa: E402

T0 = time.time()


# ---------------------------------------------------------------- Laplace-domain first-passage law
def stationary(Q):
    k = Q.shape[0]
    A = np.vstack([Q.T, np.ones(k)])
    b = np.zeros(k + 1)
    b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def psi(s, L, v, Q, D):
    """Psi_L(s) for an array of complex s with Re s > 0: shape (n, K, K)."""
    s = np.asarray(s, dtype=complex)
    k = len(v)
    n = s.shape[0]
    A = np.zeros((n, 2 * k, 2 * k), dtype=complex)
    A[:, :k, k:] = np.eye(k)
    A[:, k:, :k] = -(Q[None, :, :] - s[:, None, None] * np.eye(k)[None]) / D
    A[:, k:, k:] = -np.diag(v)[None] / D
    lam, vec = np.linalg.eig(A)
    idx = np.argsort(-lam.real, axis=1)[:, :k]
    theta = np.take_along_axis(lam, idx, axis=1)
    W = np.take_along_axis(vec[:, :k, :], idx[:, None, :], axis=2)
    E = np.exp(-theta * L)
    return np.einsum("nik,nk,nkj->nij", W, E, np.linalg.inv(W))


def invert(fhat, t, A=18.4, N=11, M=8):
    """Euler inversion (Abate & Whitt): fhat vectorised over complex s, may return trailing matrix axes."""
    t = np.asarray(t, dtype=float)
    kk = np.arange(N + M + 1)
    s = (A + 2j * np.pi * kk[None, :]) / (2 * t[:, None])
    vals = fhat(s.ravel())
    vals = vals.reshape(s.shape + vals.shape[1:]).real
    extra = (1,) * (vals.ndim - 2)
    terms = ((-1.0) ** kk).reshape((1, -1) + extra) * vals
    terms[:, 0] *= 0.5
    partial = np.cumsum(terms, axis=1)
    w = np.array([comb(M, j) for j in range(M + 1)], dtype=float) / 2.0 ** M
    acc = np.einsum("j,nj...->n...", w, partial[:, N:N + M + 1])
    return (np.exp(A / 2) / t).reshape((-1,) + extra) * acc


def density_matrix(tgrid, L, v, Q, D):
    """State-resolved first-passage density matrices on tgrid: (len(tgrid), K, K), floored at 1e-300."""
    f = invert(lambda s: psi(s, L, v, Q, D), tgrid)
    return np.maximum(f, 1e-300)


def cdf(t, L, v, Q, D, pi0):
    return invert(lambda s: np.einsum("i,nij->n", pi0, psi(s, L, v, Q, D)) / s, t, A=22.0, N=24, M=14)


def quantiles(levels, L, v, Q, D, pi0):
    levels = np.asarray(levels, float)
    vbar = float(pi0 @ v)
    lo = np.full(levels.shape, 1e-6)
    hi = np.full(levels.shape, 60.0 * L / vbar)
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        up = cdf(mid, L, v, Q, D, pi0) < levels
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
        if np.all(hi - lo < 1e-10 * hi):
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- likelihood
def unpack(theta, K):
    """theta = [v_1..v_K, log off-diagonal rates (row-major, K(K-1)), log D]."""
    v = np.array(theta[:K], float)
    rates = np.exp(theta[K:K + K * (K - 1)])
    Q = np.zeros((K, K))
    pos = 0
    for i in range(K):
        for j in range(K):
            if i != j:
                Q[i, j] = rates[pos]
                pos += 1
        Q[i, i] = -Q[i].sum()
    D = float(np.exp(theta[-1]))
    return v, Q, D


class Likelihood:
    def __init__(self, segs, taus, K, n_grid=150):
        self.K = K
        self.segs = segs                       # segment lengths
        self.taus = taus                       # (N, 3) segment times
        self.grids = []
        for j in range(len(segs)):
            tj = taus[:, j]
            qs = np.quantile(tj, np.linspace(0, 1, n_grid - 60))
            g = np.unique(np.concatenate([np.geomspace(tj.min() * 0.7, tj.max() * 1.4, 60), qs]))
            self.grids.append(g)
            # interpolation indices for the data on this grid
        self.idx = [np.clip(np.searchsorted(g, taus[:, j]) - 1, 0, len(g) - 2) for j, g in enumerate(self.grids)]
        self.frac = []
        for j, g in enumerate(self.grids):
            i = self.idx[j]
            self.frac.append((taus[:, j] - g[i]) / (g[i + 1] - g[i]))

    def matrices(self, theta):
        v, Q, D = unpack(theta, self.K)
        out = []
        for j, (L, g) in enumerate(zip(self.segs, self.grids)):
            logf = np.log(density_matrix(g, L, v, Q, D))                  # (G, K, K)
            i, w = self.idx[j], self.frac[j][:, None, None]
            out.append(np.exp((1 - w) * logf[i] + w * logf[i + 1]))        # (N, K, K)
        return v, Q, D, out

    def negloglik(self, theta):
        K = self.K
        if not np.all(np.isfinite(theta)):
            return 1e30
        try:
            v, Q, D, mats = self.matrices(theta)
            pi0 = stationary(Q)
            if np.any(pi0 < -1e-9) or np.any(v <= 0) or np.any(v > 5.0) or D > 1.0 or D < 1e-5 \
                    or np.any(np.abs(theta[K:-1]) > 8.0):
                return 1e30
            a = np.einsum("i,nij->nj", np.maximum(pi0, 0.0), mats[0])
            for m in mats[1:]:
                a = np.einsum("ni,nij->nj", a, m)
            dens = a.sum(axis=1)
            if np.any(~np.isfinite(dens)) or np.any(dens <= 0):
                return 1e30
            return -np.log(dens).sum()
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            return 1e30


def initial_guess(dets, taus):
    """Moment-based two-state start: mean velocity from the mean total transit, two velocities spread around it,
    switching rates from the mean total transit, a mid-range diffusivity."""
    segs = np.diff(np.concatenate([[0.0], dets]))
    vbar = segs.sum() / taus.sum(axis=1).mean()
    v0 = vbar * np.array([1.5, 0.6])
    rate = 2.0 / taus.sum(axis=1).mean()
    return np.concatenate([v0, np.full(2, np.log(rate)), [np.log(0.02)]])


def extend_to_three(theta2):
    """A three-state start from a two-state fit: the third state copies the faster state's velocity (scaled up by
    20%) with moderate rates in and out, so the two-state optimum is (nearly) contained in the start."""
    v, Q, D = unpack(theta2, 2)
    v3 = np.array([v[0], v[1], 1.2 * max(v)])
    r = np.exp(theta2[2:4])
    small = max(0.2 * r.mean(), 1e-2)
    rates = [r[0], small, r[1], small, small, small]      # (1->2, 1->3, 2->1, 2->3, 3->1, 3->2)
    return np.concatenate([v3, np.log(rates), [np.log(D)]])


RESTART_TOL = 0.02        # a restart that improves the log-likelihood by less than this ends the stage


def converge(fun, x0, deadline, maxfev=1500, max_restarts=12):
    """Nelder-Mead restarted from its own best point until a restart improves the objective by less than
    RESTART_TOL (Nelder-Mead stagnates on a collapsed simplex; a fresh simplex around the best point resumes the
    descent), or until the time budget is used up. Deterministic: no random numbers."""
    best = minimize(fun, x0, method="Nelder-Mead",
                    options={"maxfev": maxfev, "xatol": 1e-6, "fatol": 1e-7, "adaptive": True})
    for _ in range(max_restarts):
        if time.time() > deadline:
            break
        res = minimize(fun, best.x, method="Nelder-Mead",
                       options={"maxfev": maxfev, "xatol": 1e-6, "fatol": 1e-7, "adaptive": True})
        improved = best.fun - res.fun
        if res.fun < best.fun:
            best = res
        print(f"[fit]   restart: nll {best.fun:.3f} (improvement {improved:.4f}, {res.nfev} evaluations, "
              f"{time.time() - T0:.0f} s)", flush=True)
        if improved < RESTART_TOL:
            break
    return best


def fit(dets, taus, deadline):
    """Two-state maximum likelihood from the moment start, then the three-state fit started from it (the stated class
    has at most three states; a two-state chain is a member of the three-state class, so no model selection is
    involved: the answer is the fit with the higher likelihood, which is the three-state one unless it converged to
    the two-state solution). Each stage is run to convergence by restarted Nelder-Mead (converge); finite-difference
    quasi-Newton steps stall on the interpolated likelihood."""
    segs = np.diff(np.concatenate([[0.0], dets]))
    lik2 = Likelihood(segs, taus, 2)
    res2 = converge(lik2.negloglik, initial_guess(dets, taus), deadline, maxfev=600, max_restarts=6)
    print(f"[fit] two-state: nll {res2.fun:.3f} ({time.time() - T0:.0f} s)", flush=True)
    lik3 = Likelihood(segs, taus, 3)
    res3 = converge(lik3.negloglik, extend_to_three(res2.x), deadline, maxfev=1500, max_restarts=12)
    print(f"[fit] three-state: nll {res3.fun:.3f} ({time.time() - T0:.0f} s)", flush=True)
    if res3.fun <= res2.fun:
        return unpack(res3.x, 3), res3.fun
    return unpack(res2.x, 2), res2.fun


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    query = json.load(open(os.path.join(args.data_dir, "query.json")))
    dets = np.array(query["detector_distances"], float)
    Lq = float(query["query_distance"])
    levels = np.array(query["levels"], float)
    arr = np.loadtxt(os.path.join(args.data_dir, "arrivals.csv"), delimiter=",", skiprows=1)
    times = arr[:, 1:4]
    taus = np.column_stack([times[:, 0], times[:, 1] - times[:, 0], times[:, 2] - times[:, 1]])
    (v, Q, D), nll = fit(dets, taus, deadline=T0 + 1300)
    pi0 = np.maximum(stationary(Q), 0.0)
    pi0 /= pi0.sum()
    q = quantiles(levels, Lq, v, Q, D, pi0)
    print(f"[fit] v={v.round(4).tolist()} pi={pi0.round(4).tolist()} D={D:.5f} rates={(-np.diag(Q)).round(4).tolist()} "
          f"nll={nll:.2f}; quantiles at {Lq}: {q.round(4).tolist()} ({time.time() - T0:.0f} s)", flush=True)
    out = {"t10": float(q[0]), "t50": float(q[1]), "t90": float(q[2])}
    with open(args.output, "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()
