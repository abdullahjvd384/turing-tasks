#!/usr/bin/env python3
"""Tully-Fisher calibration by nonparametric maximum likelihood.

The joint population density h(eta, M) is a free histogram on a 2-D grid.
Each galaxy contributes p(mag, logw | cz, selected), which accounts for the
magnitude limit, homogeneous Malmquist bias (r^2 prior with the peculiar
velocity kernel), and both measurement errors.  h is fitted with the EM
(self-consistency) algorithm for truncated data; a, b and the scatter
quantiles are read from the conditional distributions of M given eta.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import argparse, json, sys, time
import numpy as np
from scipy.special import ndtr

ETA_REF = 2.5
ETA_Q = (2.35, 2.55, 2.75)


def build_kernels(cz, mag, me, x, le, mlim, sv, eta_edges, M_edges, R=41, tmax=5.0):
    N = len(cz)
    J = len(M_edges) - 1
    dM = M_edges[1] - M_edges[0]
    t = np.linspace(-tmax, tmax, R)
    A = (ndtr((eta_edges[None, 1:] - x[:, None]) / le[:, None])
         - ndtr((eta_edges[None, :-1] - x[:, None]) / le[:, None]))
    B = np.empty((N, J)); S = np.empty((N, J))
    # sub-points for bin-averaging of the selection probability
    sub = np.array([-1/3, 0.0, 1/3]) * dM
    Mc = 0.5 * (M_edges[1:] + M_edges[:-1])
    ch = 1500
    for s in range(0, N, ch):
        e = min(N, s + ch)
        r = cz[s:e, None] + sv * t[None, :]
        ok = r > 1.0
        r = np.where(ok, r, 1.0)
        w = np.where(ok, r * r * np.exp(-0.5 * t[None, :] ** 2), 0.0)
        w /= w.sum(1, keepdims=True)
        mu = 5 * np.log10(r) + 15.0
        ime = 1.0 / me[s:e]
        # P(M in bin | mag, r) kernel: N(mag | M+mu, me) integrated over M bin
        z = (mag[s:e, None, None] - mu[:, :, None] - M_edges[None, None, :]) * ime[:, None, None]
        c = ndtr(z)
        Be = np.einsum('nr,nrj->nj', w, c)
        B[s:e] = (Be[:, :-1] - Be[:, 1:]) / dM
        acc = 0.0
        for d in sub:
            z = (mlim - mu[:, :, None] - (Mc + d)[None, None, :]) * ime[:, None, None]
            acc = acc + np.einsum('nr,nrj->nj', w, ndtr(z))
        S[s:e] = acc / len(sub)
    return A, np.maximum(B, 0.0), S


def loglik(H, A, B, S):
    num = np.einsum('nj,nj->n', A @ H, B)
    den = S @ H.sum(0)
    return np.sum(np.log(num / den))


def em_step(H, A, B, S):
    num = np.einsum('nj,nj->n', A @ H, B)
    den = S @ H.sum(0)
    G = (A / num[:, None]).T @ B
    D = (1.0 / den) @ S
    Hn = H * G / D[None, :]
    return Hn / Hn.sum(), np.sum(np.log(num / den))


def fit_H(A, B, S, H0, max_iter=400, tol=1e-3, deadline=None, verbose=False):
    """SQUAREM-accelerated EM."""
    H = H0 / H0.sum()
    ll_old = -np.inf
    for it in range(max_iter):
        H1, ll0 = em_step(H, A, B, S)
        H2, ll1 = em_step(H1, A, B, S)
        r = H1 - H; v = (H2 - H1) - r
        rn = np.sqrt((r * r).sum()); vn = np.sqrt((v * v).sum())
        if vn < 1e-300:
            H = H2; break
        alpha = -max(1.0, min(rn / vn, 64.0))
        Ht = H - 2 * alpha * r + alpha * alpha * v
        Ht = np.maximum(Ht, 0.0)
        if Ht.sum() > 0:
            Ht /= Ht.sum()
            llt = loglik(Ht, A, B, S) if alpha < -1.0 else np.inf
            if alpha == -1.0 or not np.isfinite(llt) or llt < ll1:
                Ht = H2
        else:
            Ht = H2
        H = Ht
        if verbose and it % 10 == 0:
            print(it, ll1, alpha, file=sys.stderr)
        if abs(ll1 - ll_old) < tol and it > 5:
            break
        ll_old = ll1
        if deadline is not None and time.time() > deadline:
            break
    return H


def wquant(grid_edges, p, q):
    c = np.concatenate([[0.0], np.cumsum(p)])
    c /= c[-1]
    return np.interp(q, c, grid_edges)


def summarize(H, eta_c, M_edges, A, B, S):
    Mc = 0.5 * (M_edges[1:] + M_edges[:-1])
    phi = H.sum(1)
    # expected number of catalogue galaxies attributed to each eta bin
    num = np.einsum('nj,nj->n', A @ H, B)
    Neff = ((A / num[:, None]) * ((B @ H.T))).sum(0)
    mean = (H @ Mc) / np.maximum(phi, 1e-300)
    return phi, Neff, mean


def estimate(df, sv_info, verbose=False, deadline=None, d_eta=0.025, dM=0.1):
    cz = df['cz'].to_numpy(float); mag = df['mag'].to_numpy(float)
    me = df['mag_err'].to_numpy(float); x = df['logw'].to_numpy(float)
    le = df['logw_err'].to_numpy(float)
    mlim = float(sv_info['mag_limit']); sv = float(sv_info['sigma_v'])
    lo = np.floor((np.min(x - 3 * le)) / d_eta) * d_eta
    hi = np.ceil((np.max(x + 3 * le)) / d_eta) * d_eta
    lo = max(lo, 1.2); hi = min(hi, 3.4)
    eta_edges = np.arange(lo, hi + 0.5 * d_eta, d_eta)
    y = mag - (5 * np.log10(np.maximum(cz, 50.0)) + 15)
    Mlo = np.floor(np.percentile(y, 0.0) - 1.5); Mhi = np.ceil(np.percentile(y, 100.0) + 1.5)
    M_edges = np.arange(Mlo, Mhi + 0.5 * dM, dM)
    A, B, S = build_kernels(cz, mag, me, x, le, mlim, sv, eta_edges, M_edges)
    I = len(eta_edges) - 1; J = len(M_edges) - 1
    H = fit_H(A, B, S, np.ones((I, J)), verbose=verbose, deadline=deadline)
    eta_c = 0.5 * (eta_edges[1:] + eta_edges[:-1])
    return H, eta_c, eta_edges, M_edges, A, B, S


def derive(H, eta_c, eta_edges, M_edges, A, B, S):
    phi, Neff, mean = summarize(H, eta_c, M_edges, A, B, S)
    use = Neff > 20
    W = np.where(use, Neff, 0.0)
    X = np.vstack([np.ones_like(eta_c), eta_c - ETA_REF]).T
    sw = np.sqrt(W)
    coef = np.linalg.lstsq(X * sw[:, None], mean * sw, rcond=None)[0]
    a, b = coef
    q10 = np.full(len(eta_c), np.nan); q90 = q10.copy()
    for i in np.where(use)[0]:
        e = M_edges - (a + b * (eta_c[i] - ETA_REF))
        q10[i], q90[i] = wquant(e, H[i], [0.1, 0.9])
    return a, b, q10, q90, W, mean


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    import pandas as pd
    df = pd.read_csv(os.path.join(args.data_dir, 'galaxies.csv'))
    info = json.load(open(os.path.join(args.data_dir, 'survey.json')))
    res = estimate(df, info, verbose=args.verbose, deadline=t0 + 400)
    a, b, q10, q90, W, mean = derive(*res)
    eta_c = res[1]
    out = []
    for e in ETA_Q:
        ok = W > 0
        k = np.exp(-0.5 * ((eta_c - e) / 0.05) ** 2) * W
        Xl = np.vstack([np.ones_like(eta_c), eta_c - e]).T[ok]
        sw = np.sqrt(k[ok])
        c10 = np.linalg.lstsq(Xl * sw[:, None], q10[ok] * sw, rcond=None)[0][0]
        c90 = np.linalg.lstsq(Xl * sw[:, None], q90[ok] * sw, rcond=None)[0][0]
        out.append([float(c10), float(c90)])
    if args.verbose:
        for i in range(len(eta_c)):
            print(f'{eta_c[i]:.3f} {W[i]:8.1f} {mean[i]:8.3f} {q10[i]:7.3f} {q90[i]:7.3f}', file=sys.stderr)
        print('time', time.time() - t0, file=sys.stderr)
    with open(args.output, 'w') as f:
        json.dump({'zero_point': float(a), 'slope': float(b), 'scatter_quantiles': out}, f)


if __name__ == '__main__':
    main()
