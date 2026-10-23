"""Reference estimator for smfret-photon-kinetics-blinking-disorder.

Exact photon-by-photon maximum likelihood on the product of two independent continuous-time Markov chains:

  chain 1 (n1 = 2K states): conformation (H, L) x modulation level z_k (k = 1..K, fixed grid on [0.2, 4]);
          H -> L at k_HL, L -> H at k_LH0 z_k; the level is redrawn from the weights w at rate rho and moves
          to a neighbouring level at Metropolis rates eta min(1, w_b / w_a), so w is its stationary law (a
          flexible stand-in for the unstated modulation process, from abrupt to gradual changes);
  chain 2 (n2 = 1 + ND states): acceptor bright, or one of ND dark phases; bright -> dark phase j at
          k_b p_j, dark phase j -> bright at r_j (a hyperexponential stand-in for the unstated dark law).

The photons form a Poisson process of constant rate whatever the state, so only their colours carry
information: a photon is an acceptor photon with probability eps_H, eps_L (acceptor bright, conformation H, L)
or eps_D (acceptor dark). With timestamps in whole microseconds, the state row-vector (an n1 x n2 matrix a)
evolves between photons as a <- E1[d]^T a E2[d], E[d] = expm(Q tick)^d (a table of powers), and a photon of
colour c multiplies a elementwise by the colour probabilities. The record starts in the stationary law.

The gradient is exact: one forward-backward pass gives dlogL/dE[d] for every table entry, the adjoint of the
table recursion gives dlogL/dexpm(Q tick), and the adjoint Frechet derivative of expm gives dlogL/dQ.

Fit: L-BFGS-B, first without modulation (K = 1), then the full model warm-started from it.
Scored output: k_HL and the stationary mean of the L -> H rate, k_LH = k_LH0 * sum_k w_k z_k.

usage: python3 estimate.py --data-dir DIR --output FILE
"""
import argparse
import json
import os
import time

import numba as nb
import numpy as np
import pandas as pd
from scipy.linalg import expm, expm_frechet
from scipy.optimize import minimize
from scipy.special import expit

TICK = 0.001                      # ms per timestamp unit (1 us)
NTAB = 2048                       # table of one-tick powers; longer gaps are split by null photons
K = 4                             # modulation levels
ND = 2                            # dark phases
ZLO, ZHI = 0.2, 4.0
TIME_BUDGET = 480.0               # seconds; the fit returns its best point if this is exceeded
T0 = time.time()


@nb.njit(cache=True)
def _mol(delays, colors, k0, k1, E1, E2, emis, init1, init2, grad, GE1, GE2, Gem, Gi1, Gi2, A, S):
    n1 = E1.shape[1]; n2 = E2.shape[1]
    a = np.empty((n1, n2)); tmp = np.empty((n1, n2)); pred = np.empty((n1, n2))
    for i in range(n1):
        for j in range(n2):
            a[i, j] = init1[i] * init2[j]
    ll = 0.0
    for k in range(k0, k1):
        d = delays[k]; c = colors[k]
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n1):
                    s += E1[d, q, i] * a[q, j]
                tmp[i, j] = s
        st = 0.0
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n2):
                    s += tmp[i, q] * E2[d, q, j]
                u = s * emis[c, i, j]
                a[i, j] = u
                st += u
        S[k] = st
        ll += np.log(st)
        for i in range(n1):
            for j in range(n2):
                a[i, j] /= st
                A[k, i, j] = a[i, j]
    if not grad:
        return ll
    beta = np.ones((n1, n2)); X = np.empty((n1, n2)); aE2 = np.empty((n1, n2)); E1a = np.empty((n1, n2))
    nb_ = np.empty((n1, n2))
    for k in range(k1 - 1, k0 - 1, -1):
        d = delays[k]; c = colors[k]; st = S[k]
        if k > k0:
            for i in range(n1):
                for j in range(n2):
                    tmp[i, j] = A[k - 1, i, j]
        else:
            for i in range(n1):
                for j in range(n2):
                    tmp[i, j] = init1[i] * init2[j]
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n1):
                    s += E1[d, q, i] * tmp[q, j]
                E1a[i, j] = s
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n2):
                    s += E1a[i, q] * E2[d, q, j]
                pred[i, j] = s
        for i in range(n1):
            for j in range(n2):
                X[i, j] = emis[c, i, j] * beta[i, j] / st
                Gem[c, i, j] += pred[i, j] * beta[i, j] / st
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n2):
                    s += tmp[i, q] * E2[d, q, j]
                aE2[i, j] = s
        for q in range(n1):
            for i in range(n1):
                s = 0.0
                for j in range(n2):
                    s += aE2[q, j] * X[i, j]
                GE1[d, q, i] += s
        for q in range(n2):
            for j in range(n2):
                s = 0.0
                for i in range(n1):
                    s += E1a[i, q] * X[i, j]
                GE2[d, q, j] += s
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n2):
                    s += X[i, q] * E2[d, j, q]
                aE2[i, j] = s
        for i in range(n1):
            for j in range(n2):
                s = 0.0
                for q in range(n1):
                    s += E1[d, i, q] * aE2[q, j]
                nb_[i, j] = s
        for i in range(n1):
            for j in range(n2):
                beta[i, j] = nb_[i, j]
    for i in range(n1):
        for j in range(n2):
            Gi1[i] += beta[i, j] * init2[j]
            Gi2[j] += beta[i, j] * init1[i]
    return ll


@nb.njit(cache=True, parallel=True)
def _all(delays, colors, starts, E1, E2, emis, init1, init2, grad, nchunk):
    nmol = starts.shape[0] - 1
    n1 = E1.shape[1]; n2 = E2.shape[1]
    nt = E1.shape[0] if grad else 1
    GE1 = np.zeros((nchunk, nt, n1, n1)); GE2 = np.zeros((nchunk, nt, n2, n2))
    Gem = np.zeros((nchunk, 3, n1, n2)); Gi1 = np.zeros((nchunk, n1)); Gi2 = np.zeros((nchunk, n2))
    lls = np.zeros(nchunk)
    A = np.empty((delays.shape[0], n1, n2)); S = np.empty(delays.shape[0])
    for ch in nb.prange(nchunk):
        for m in range(ch, nmol, nchunk):
            lls[ch] += _mol(delays, colors, starts[m], starts[m + 1], E1, E2, emis, init1, init2, grad,
                            GE1[ch], GE2[ch], Gem[ch], Gi1[ch], Gi2[ch], A, S)
    return lls.sum(), GE1.sum(0), GE2.sum(0), Gem.sum(0), Gi1.sum(0), Gi2.sum(0)


def _table(Q):
    E = np.empty((NTAB, Q.shape[0], Q.shape[0]))
    E[0] = np.eye(Q.shape[0])
    E1 = expm(Q * TICK)
    E[1] = E1
    for i in range(2, NTAB):
        E[i] = E[i - 1] @ E1
    return E, E1


def _table_adjoint(E, E1, G):
    G = G.copy()
    g1 = np.zeros_like(E1)
    for i in range(NTAB - 1, 1, -1):
        g1 += E[i - 1].T @ G[i]
        G[i - 1] += G[i] @ E1.T
    return g1 + G[1]


def _stat(Q):
    n = Q.shape[0]
    b = np.zeros(n + 1); b[-1] = 1.0
    return np.linalg.lstsq(np.vstack([Q.T, np.ones(n)]), b, rcond=None)[0]


def unpack(th, k, nd):
    """theta -> parameters. eps ordered eps_D < eps_L < eps_H by construction."""
    P = {"kHL": np.exp(th[0]), "kLH0": np.exp(th[1])}
    eD = expit(th[2]); eL = eD + (1 - eD) * expit(th[3]); eH = eL + (1 - eL) * expit(th[4])
    P.update(eD=eD, eL=eL, eH=eH)
    i = 5
    if k > 1:
        w = np.exp(np.concatenate([[0.0], th[i:i + k - 1]])); i += k - 1
        P.update(w=w / w.sum(), rho=np.exp(th[i]), eta=np.exp(th[i + 1])); i += 2
        c = np.concatenate([[0.0], np.cumsum(np.exp(th[i:i + k - 1]))]); i += k - 1
        P["z"] = np.exp(c - c.mean())
    else:
        P.update(w=np.ones(1), z=np.ones(1), rho=0.0, eta=0.0)
    if nd > 0:
        p = np.exp(np.concatenate([[0.0], th[i + 1:i + nd]]))
        P.update(kb=np.exp(th[i]), pj=p / p.sum(), rj=np.exp(th[i + nd:i + 2 * nd])); i += 2 * nd
    else:
        P.update(kb=0.0, pj=np.ones(0), rj=np.ones(0))
    P["G"] = _zgen(P)
    P["pi"] = _stat(P["G"]) if k > 1 else np.ones(1)
    P["kLH"] = P["kLH0"] * float(P["pi"] @ P["z"])
    return P


def _zgen(P):
    """Generator of the modulation levels: redraw from w at rate rho, plus moves to a neighbouring level with
    Metropolis rates eta * min(1, w_b / w_a) (detailed balance with w), which keep w stationary."""
    k = len(P["z"])
    G = np.zeros((k, k))
    for a in range(k):
        for b in range(k):
            if b != a:
                G[a, b] = P["rho"] * P["w"][b]
                if abs(a - b) == 1:
                    G[a, b] += P["eta"] * min(1.0, P["w"][b] / P["w"][a])
    np.fill_diagonal(G, -G.sum(1))
    return G


def build(P):
    k = len(P["z"]); nd = len(P["rj"])
    Q1 = np.zeros((2 * k, 2 * k))
    for a in range(k):
        Q1[a, k + a] += P["kHL"]
        Q1[k + a, a] += P["kLH0"] * P["z"][a]
        for c in range(2):
            for b in range(k):
                if b != a:
                    Q1[c * k + a, c * k + b] += P["G"][a, b]
    np.fill_diagonal(Q1, -Q1.sum(1))
    Q2 = np.zeros((1 + nd, 1 + nd))
    for j in range(nd):
        Q2[0, 1 + j] = P["kb"] * P["pj"][j]
        Q2[1 + j, 0] = P["rj"][j]
    np.fill_diagonal(Q2, -Q2.sum(1))
    eps = np.zeros((2 * k, 1 + nd))
    eps[:k, 0] = P["eH"]; eps[k:, 0] = P["eL"]; eps[:, 1:] = P["eD"]
    return Q1, Q2, np.stack([1 - eps, eps])


def value_and_grad(theta, data, bld, nchunk, h=1e-7):
    Q1, Q2, emis = bld(theta)
    E1t, E1 = _table(Q1); E2t, E2 = _table(Q2)
    em3 = np.concatenate([emis, np.ones((1,) + emis.shape[1:])])
    i1, i2 = _stat(Q1), _stat(Q2)
    ll, GE1, GE2, Gem, Gi1, Gi2 = _all(*data, E1t, E2t, em3, i1, i2, True, nchunk)
    # adjoint of the Frechet derivative of expm: <G, L(A, dA)> = <L(A^T, G), dA>
    F1 = expm_frechet(Q1.T * TICK, _table_adjoint(E1t, E1, GE1), compute_expm=False) * TICK
    F2 = expm_frechet(Q2.T * TICK, _table_adjoint(E2t, E2, GE2), compute_expm=False) * TICK
    g = np.zeros(len(theta))
    for j in range(len(theta)):                 # the cheap maps theta -> (Q, emis, init): forward differences
        t2 = theta.copy(); t2[j] += h
        q1, q2, em = bld(t2)
        g[j] = ((F1 * (q1 - Q1)).sum() + (F2 * (q2 - Q2)).sum() + (Gem[:2] * (em - emis)).sum()
                + Gi1 @ (_stat(q1) - i1) + Gi2 @ (_stat(q2) - i2)) / h
    return ll, g


def load(data_dir):
    ph = pd.read_csv(os.path.join(data_dir, "photons.csv"), dtype={"molecule": np.int64, "time_us": np.int64,
                                                                   "channel": np.int64})
    ph = ph.sort_values(["molecule", "time_us"], kind="stable")
    delays, colors, starts = [], [], [0]
    for _, g in ph.groupby("molecule", sort=True):
        t = g["time_us"].to_numpy(); c = g["channel"].to_numpy()
        d = np.diff(np.concatenate([[0], t]))
        long_ = d >= NTAB
        if long_.any():                          # split long gaps with null photons (colour 2)
            dd, cc = [], []
            for di, ci in zip(d, c):
                while di >= NTAB:
                    dd.append(NTAB - 1); cc.append(2); di -= NTAB - 1
                dd.append(di); cc.append(ci)
            d, c = np.array(dd), np.array(cc)
        delays.append(d); colors.append(c); starts.append(starts[-1] + len(d))
    return (np.concatenate(delays).astype(np.int64), np.concatenate(colors).astype(np.int64),
            np.array(starts, np.int64))


class _Budget(Exception):
    pass


def subset(data, frac):
    """Every molecule whose index is a multiple of round(1 / frac): a deterministic subsample."""
    delays, colors, starts = data
    step = max(1, int(round(1.0 / frac)))
    d, c, s = [], [], [0]
    for m in range(0, len(starts) - 1, step):
        d.append(delays[starts[m]:starts[m + 1]]); c.append(colors[starts[m]:starts[m + 1]])
        s.append(s[-1] + starts[m + 1] - starts[m])
    return np.concatenate(d), np.concatenate(c), np.array(s, np.int64)


def fit(data, k, nd, th0, nchunk, budget, maxiter=500):
    bld = lambda th: build(unpack(th, k, nd))
    best = {"f": np.inf, "x": th0.copy()}

    def f(th):
        if time.time() - T0 > budget:
            raise _Budget
        ll, g = value_and_grad(th, data, bld, nchunk)
        if -ll < best["f"]:
            best.update(f=-ll, x=th.copy())
        return -ll, -g

    try:
        r = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        x = r.x if r.fun <= best["f"] else best["x"]
    except _Budget:
        x = best["x"]
    return x, unpack(x, k, nd)


def initial(data, nd=ND):
    """Starting point from colour statistics in 1-ms windows (eps levels) and generic rates."""
    delays, colors, starts = data
    fr = []
    for m in range(len(starts) - 1):
        t = np.cumsum(delays[starts[m]:starts[m + 1]]) // 1000
        c = colors[starts[m]:starts[m + 1]]
        keep = c != 2
        n = np.bincount(t[keep]); a = np.bincount(t[keep], weights=c[keep])
        ok = n >= 8
        fr.append(a[ok] / n[ok])
    fr = np.concatenate(fr)
    eD, eL, eH = np.clip(np.quantile(fr, [0.02, 0.3, 0.85]), [0.01, 0.05, 0.1], [0.3, 0.7, 0.95])
    eL = max(eL, eD + 0.05); eH = max(eH, eL + 0.1)
    lg = lambda p: np.log(p / (1 - p))
    th = [0.0, 0.0, lg(eD), lg((eL - eD) / (1 - eD)), lg((eH - eL) / (1 - eL))]
    if nd > 0:                      # bright -> dark rate, dark-phase weights, dark-phase exit rates
        th += [np.log(0.2)] + [0.0] * (nd - 1) + list(np.log(np.geomspace(5.0, 0.5, nd)))
    return np.array(th)


def estimate(data_dir, k=K, nd=ND):
    """Fit the model with k modulation levels and nd dark phases; return the two scored rates."""
    nchunk = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    nchunk = max(1, min(8, nchunk, nb.config.NUMBA_NUM_THREADS))
    nb.set_num_threads(nchunk)
    data = load(data_dir)
    # stage 1: no modulation; stage 2: full model on a third of the molecules; stage 3: full model, all data
    th1, P = fit(data, 1, nd, initial(data, nd), nchunk, budget=150.0)
    if k > 1:
        th0 = np.concatenate([th1[:5], np.zeros(k - 1), [np.log(0.03), np.log(0.03)],
                              np.full(k - 1, np.log(np.log(20.0) / (k - 1))), th1[5:]])
        th2, _ = fit(subset(data, 1 / 3), k, nd, th0, nchunk, budget=330.0)
        _, P = fit(data, k, nd, th2, nchunk, budget=TIME_BUDGET)
    return {"k_HL": float(P["kHL"]), "k_LH": float(P["kLH"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.output, "w") as fh:
        json.dump(estimate(args.data_dir), fh)


if __name__ == "__main__":
    main()
