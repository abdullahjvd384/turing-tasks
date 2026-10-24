"""Structurally independent comparator for employment-state-dependence-misreported-panel (task 393545).

Same stated model, a different model class for the two unspecified objects, and its own code:
  * W: levels fixed on the grid -2.5, -2.0, ..., 2.5 (11 levels) with FREE stationary weights pi, moving by a
    REVERSIBLE kernel P = (1 - r - m) I + r 1 pi^T + m M(pi), where r is the monthly probability of a redraw from
    pi and M(pi) a nearest-neighbour Metropolis move that keeps pi stationary, with r, m <= 0.04 so that W keeps its
    value with probability at least 0.92 as stated (the reference instead uses a free
    6-state chain with free levels and a free, generally non-reversible, transition matrix);
  * alpha: free weights on the fixed half-integer grid -6.5, -6.0, ..., 7.0 (the reference: free support points);
  * the true state is latent, with misreporting probabilities e0, e1 and verified months, as stated;
  * month 0: the stationary law of (W, s) given alpha, as stated.
Fit: EM-type iterations without acceleration; the E-step is a scaled forward-backward per person and alpha point;
the hidden chain is (W level, true state) with dense transition matrices (the reference factorises them); the
M-step updates the alpha weights and e0, e1 in closed form and maximises the expected complete-data log-likelihood over
(beta, gamma, pi, r, m) jointly with L-BFGS (numerical gradient). No separate profile step.

usage: python3 comparator.py --data-dir <DIR> --output <FILE>   (or estimate(data_dir) from Python)
"""
import argparse
import json
import os

import numba as nb
import numpy as np
from scipy.optimize import minimize

W_LEVELS = np.arange(-2.5, 2.51, 0.5)
A_GRID = np.arange(-6.5, 7.01, 0.5)
MAX_ITER = 100


def logistic(z):
    return 1.0 / (1.0 + np.exp(-z))


def kernel(pi, r, m):
    n = len(pi)
    M = np.zeros((n, n))
    for i in range(n):
        for j in (i - 1, i + 1):
            if 0 <= j < n:
                M[i, j] = 0.5 * min(1.0, pi[j] / pi[i])
        M[i, i] = 1.0 - M[i].sum()
    return (1.0 - r - m) * np.eye(n) + r * np.tile(pi, (n, 1)) + m * M


def start_law(ag, P, b, g, px):
    """Stationary law of (W, s) given each alpha point: [k, j, a] (one batched linear solve)."""
    n = len(W_LEVELS); K = len(ag); ap = np.arange(2.0)
    z = ag[:, None, None] + W_LEVELS[None, :, None] + g * ap[None, None, :]
    q = (1 - px) * logistic(z) + px * logistic(z + b)                     # [k, j2, ap]
    qT = np.transpose(q, (0, 2, 1))                                       # [k, ap, j2]
    T = np.zeros((K, n, 2, n, 2))
    T[..., 1] = P[None, :, None, :] * qT[:, None, :, :]
    T[..., 0] = P[None, :, None, :] * (1 - qT)[:, None, :, :]
    T = T.reshape(K, 2 * n, 2 * n)
    A = np.transpose(T, (0, 2, 1)) - np.eye(2 * n)[None]
    A[:, -1, :] = 1.0
    rhs = np.zeros((K, 2 * n, 1)); rhs[:, -1, 0] = 1.0
    return np.clip(np.linalg.solve(A, rhs)[:, :, 0], 1e-300, None).reshape(K, n, 2)


def transitions(ag, P, b, g):
    """Dense transition matrices of the hidden chain z = 2 j + a (W level j, true state a), per alpha point and
    outreach value: T[k, x, (j, ap), (j2, a)] = P[j, j2] * P(s = a | alpha_k, w_j2, x, ap)."""
    n = len(W_LEVELS); K = len(ag)
    T = np.zeros((K, 2, n, 2, n, 2))
    for x in range(2):
        for ap in range(2):
            q = logistic(ag[:, None] + W_LEVELS[None, :] + b * x + g * ap)           # [k, j2]
            T[:, x, :, ap, :, 1] = P[None, :, :] * q[:, None, :]
            T[:, x, :, ap, :, 0] = P[None, :, :] * (1 - q)[:, None, :]
    return T.reshape(K, 2, 2 * n, 2 * n)


@nb.njit(parallel=True, cache=True)
def _posteriors(R, V, X, Tm, init, act, aw, e0, e1, nt):
    """Scaled forward-backward on the dense hidden chain z = 2 j + a for every person and alpha point. Returns
    loglik, month-0 posterior [k, z], expected transitions C[k, x, z, z2] and expected (true state, report) counts,
    summed over persons (processed in nt interleaved groups)."""
    N, T = R.shape; K = Tm.shape[0]; n2 = Tm.shape[2]
    emis = np.empty((2, 2)); emis[0, 0] = 1 - e0; emis[0, 1] = e0; emis[1, 0] = e1; emis[1, 1] = 1 - e1
    LL = np.zeros(nt); P0 = np.zeros((nt, K, n2)); C = np.zeros((nt, K, 2, n2, n2)); CR = np.zeros((nt, 2, 2))
    for th in nb.prange(nt):
        al = np.zeros((K, T, n2)); be = np.zeros((T, n2)); sc = np.zeros((K, T)); lk = np.zeros(K); e = np.zeros((T, n2))
        for i in range(th, N, nt):
            for t in range(T):
                for z in range(n2):
                    a = z % 2
                    e[t, z] = emis[a, R[i, t]] if (V[i, t] < 0 or V[i, t] == a) else 0.0
            for k in range(K):
                if not act[k]:
                    lk[k] = -np.inf
                    continue
                s = 0.0
                for z in range(n2):
                    al[k, 0, z] = init[k, z] * e[0, z]; s += al[k, 0, z]
                for z in range(n2):
                    al[k, 0, z] /= s
                sc[k, 0] = s; tot = np.log(s)
                for t in range(1, T):
                    x = X[i, t]; s = 0.0
                    for z2 in range(n2):
                        v = 0.0
                        for z in range(n2):
                            v += al[k, t - 1, z] * Tm[k, x, z, z2]
                        al[k, t, z2] = v * e[t, z2]; s += al[k, t, z2]
                    for z2 in range(n2):
                        al[k, t, z2] /= s
                    sc[k, t] = s; tot += np.log(s)
                lk[k] = np.log(aw[k]) + tot
            mx = lk.max(); zz = 0.0
            for k in range(K):
                if act[k]:
                    zz += np.exp(lk[k] - mx)
            li = mx + np.log(zz); LL[th] += li
            for k in range(K):
                if not act[k]:
                    continue
                w = np.exp(lk[k] - li)
                if w < 1e-12:
                    continue
                for z in range(n2):
                    be[T - 1, z] = 1.0
                for t in range(T - 1, 0, -1):
                    x = X[i, t]
                    for z in range(n2):
                        v = 0.0
                        for z2 in range(n2):
                            v += Tm[k, x, z, z2] * e[t, z2] * be[t, z2]
                        be[t - 1, z] = v / sc[k, t]
                for t in range(T):
                    for z in range(n2):
                        q = w * al[k, t, z] * be[t, z]
                        CR[th, z % 2, R[i, t]] += q
                        if t == 0:
                            P0[th, k, z] += q
                for t in range(1, T):
                    x = X[i, t]
                    for z in range(n2):
                        f = w * al[k, t - 1, z] / sc[k, t]
                        if f == 0.0:
                            continue
                        for z2 in range(n2):
                            C[th, k, x, z, z2] += f * Tm[k, x, z, z2] * e[t, z2] * be[t, z2]
    return LL.sum(), P0.sum(0), C.sum(0), CR.sum(0)


def _unpack(th):
    b, g = th[0], th[1]
    z = np.r_[0.0, th[2:2 + len(W_LEVELS) - 1]]; pi = np.exp(z - z.max()); pi /= pi.sum()
    r = 0.04 / (1 + np.exp(-th[-2])); m = 0.04 / (1 + np.exp(-th[-1]))      # moves in at most 8 % of months
    return b, g, pi, r, m


def fit(R, V, X, verbose=False):
    px = float(X.mean()); K = len(A_GRID); n = len(W_LEVELS)
    aw = np.full(K, 1.0 / K); e0 = e1 = 0.03
    th = np.r_[0.5, 0.5, -0.1 * (W_LEVELS[1:] ** 2 - W_LEVELS[0] ** 2), 0.0, 0.0]
    old = -np.inf; xs = np.arange(2.0)
    for it in range(MAX_ITER):
        b, g, pi, r, m = _unpack(th)
        P = kernel(pi, r, m); init = start_law(A_GRID, P, b, g, px).reshape(K, 2 * n)
        act = aw > 1e-8
        ll, p0, C, cr = _posteriors(R, V, X, transitions(A_GRID, P, b, g), init, act, aw, e0, e1, 2 * nb.get_num_threads())
        aw = p0.sum(1) / R.shape[0]; aw[aw < 1e-8] = 0; aw /= aw.sum()
        e0 = min(max(cr[0, 1] / cr[0].sum(), 1e-6), 0.3); e1 = min(max(cr[1, 0] / cr[1].sum(), 1e-6), 0.3)
        C6 = C.reshape(K, 2, n, 2, n, 2)                          # [k, x, j, ap, j2, a]
        c1 = np.transpose(C6[..., 1].sum(axis=2), (0, 3, 1, 2))   # [k, j2, x, ap]
        c0 = np.transpose(C6[..., 0].sum(axis=2), (0, 3, 1, 2))
        cw = C6.sum(axis=(0, 1, 3, 5))                            # [j, j2]
        p0 = p0.reshape(K, n, 2)

        def q(t):
            bb, gg, pp, rr, mm = _unpack(t)
            z = A_GRID[:, None, None, None] + W_LEVELS[None, :, None, None] + bb * xs[None, None, :, None] + gg * xs[None, None, None, :]
            f = (c1 * np.logaddexp(0, -z) + c0 * np.logaddexp(0, z)).sum()
            PP = kernel(pp, rr, mm)
            f -= (cw * np.log(np.clip(PP, 1e-300, None))).sum()
            f -= (p0 * np.log(start_law(A_GRID, PP, bb, gg, px))).sum()
            return f
        th = minimize(q, th, method="L-BFGS-B", options=dict(maxiter=40)).x
        if verbose:
            print(it, round(ll, 3), round(th[1], 4), round(th[0], 4), round(e0, 4), round(e1, 4), flush=True)
        if ll - old < 0.05 and it > 10:
            break
        old = ll
    b, g, pi, r, m = _unpack(th)
    s = A_GRID[:, None] + W_LEVELS[None, :]
    return {"gamma": float(g), "delta": float(aw @ (logistic(s + g) - logistic(s)) @ pi)}


def read_panel(path):
    raw = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    persons, pidx = np.unique(raw[:, 0], return_inverse=True)
    t = raw[:, 1] - raw[:, 1].min()
    R = np.zeros((len(persons), t.max() + 1), np.int64); V = np.full_like(R, -1); X = np.zeros_like(R)
    R[pidx, t] = raw[:, 2]; V[pidx, t] = raw[:, 3]; X[pidx, t] = raw[:, 4]
    return R, V, X


def estimate(data_dir):
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    nb.set_num_threads(max(1, min(ncpu, nb.config.NUMBA_NUM_THREADS)))
    R, V, X = read_panel(os.path.join(data_dir, "panel.csv"))
    return fit(R, V, X)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(estimate(a.data_dir), fh)
