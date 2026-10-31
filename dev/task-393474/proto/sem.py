"""Prototype: #393534's stochastic EM + per-call salience nu (collapsed), with modes.

modes: np (nonparametric salience law on a grid, collapsed Gibbs), gamma (gamma salience, collapsed),
       plain (#393534 reference, nu = 1; V from sampled-label count moments), nocm (np, no co-evoked term),
       nolevel (np, constant level)
usage: python sem.py <data_dir> <mode> [sweeps] [seed]  -> one JSON line on stdout
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import math
import sys
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln

from base393534 import (D, L_CUT, DAY, DT, K, Q, LOG_RANGE, W, HB, NMAX, C_LO, C_HI, G_LO, G_HI,
                        make_pairs, gdens, gcdf, ffbs)

G_LO = float(os.environ.get('G_LO', G_LO)); G_HI = float(os.environ.get('G_HI', G_HI))
NG = 41
GRID = np.linspace(0.0, 10.0, NG)
NT = 80


@njit(cache=False)
def gibbs(c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol, nch,
          u, pchild, ET, cb, mode, logpi, kgam, use_cm):
    N = c.shape[0]; hw = W / HB
    R = np.zeros(NMAX + 1)
    for n in range(NMAX):
        R[n] = (n + 1) * pcount[n + 1] / max(pcount[n], 1e-300)
    wbuf = np.zeros(4096); kind = np.zeros(4096, np.int64); who = np.zeros(4096, np.int64)
    G = logpi.shape[0]
    for k in range(N):
        if lab[k] == 0 and nfol[k] > 0:
            pchild[k] = 0.0
            continue
        if lab[k] == 1:
            nfol[par[k]] -= 1
        elif lab[k] == 2:
            nch[par[k]] -= 1
        i = c[k]
        wbuf[0] = Lq[Lidx[i, step[k]]] * phi[i, binidx[k]] * pcount[0]; kind[0] = 0; who[0] = -1
        tot = wbuf[0]; tch = 0.0
        m = 1
        for pp in range(kptr[k], kptr[k + 1]):
            if m >= 4094:
                break
            l = pl[pp]; j = c[l]
            nl = nch[l]
            if mode == 2:
                e = 1.0
            elif cb[l] >= L_CUT and nl < NT:
                e = ET[j, nl]
            else:
                ml = 0.0
                for ii in range(D):
                    ml += A[ii, j]
                ml *= gcdf(cb[l], cpar[j], gpar[j])
                if mode == 1:
                    e = (kgam + nl) / (kgam + ml)
                else:
                    mx = -1e300
                    for g in range(G):
                        if GRID_[g] > 0.0:
                            v = logpi[g] + nl * math.log(GRID_[g]) - GRID_[g] * ml
                            if v > mx:
                                mx = v
                    if nl == 0 and logpi[0] > mx:
                        mx = logpi[0]
                    s0 = 0.0; s1 = 0.0
                    for g in range(G):
                        if GRID_[g] > 0.0:
                            w = math.exp(logpi[g] + nl * math.log(GRID_[g]) - GRID_[g] * ml - mx)
                        elif nl == 0:
                            w = math.exp(logpi[g] - mx)
                        else:
                            w = 0.0
                        s0 += w; s1 += w * GRID_[g]
                    e = s1 / s0
            v = A[i, j] * gdens(lag[pp], cpar[j], gpar[j]) * e
            wbuf[m] = v; kind[m] = 2; who[m] = l; tot += v; tch += v; m += 1
            if use_cm and lag[pp] <= W and lag[pp] > 0.0 and lab[l] == 0 and nfol[l] < NMAX:
                b = min(int(lag[pp] / hw), HB - 1)
                v = R[nfol[l]] * q[j, i] * h[b] / hw
                wbuf[m] = v; kind[m] = 1; who[m] = l; tot += v; m += 1
        pchild[k] = tch / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += wbuf[r]
            if x <= acc:
                s = r; break
        lab[k] = kind[s]; par[k] = who[s]
        if kind[s] == 1:
            nfol[who[s]] += 1
        elif kind[s] == 2:
            nch[who[s]] += 1


GRID_ = GRID  # global read by numba as a constant array


@njit(cache=False)
def kernel_obj(x, lags_j, cb_j, w_j):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for s in lags_j:
        v += np.log(max(gdens(s, cc, gg), 1e-300))
    M = 0.0
    for b in range(cb_j.shape[0]):
        M += w_j[b] * gcdf(cb_j[b], cc, gg)
    return -(v - lags_j.shape[0] * np.log(M))


def post_table(logpi, m, Nmax):
    """E[nu | N, m] for N = 0..Nmax-1 and the posterior weights (Nmax x G)."""
    Ns = np.arange(Nmax)[:, None]
    with np.errstate(divide="ignore"):
        lg = np.where(GRID[None, :] > 0, Ns * np.log(np.where(GRID > 0, GRID, 1.0))[None, :], np.where(Ns == 0, 0.0, -np.inf))
    lw = logpi[None, :] + lg - GRID[None, :] * m
    lw -= lw.max(1, keepdims=True)
    w = np.exp(lw); w /= w.sum(1, keepdims=True)
    return w @ GRID, w


def fit(data_dir, mode="np", sweeps=400, seed=0):
    md = {"np": 0, "gamma": 1, "plain": 2, "nocm": 0, "nolevel": 0}[mode]
    use_cm = mode != "nocm"
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/calls.csv"); rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["species"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    N = len(t); T = t1 - t0; nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    kptr, pl, lag = make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.6 * n / T)[:, None], K, 1)
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    nch = np.zeros(N, np.int64)
    Lidx = np.full((D, nsteps), Q // 2, np.int64)
    pchild = np.zeros(N)
    pinit = os.environ.get("PI_INIT", "exp")
    if pinit == "exp":
        pi = np.exp(-GRID)
    elif pinit == "narrow":
        pi = np.exp(-0.5 * ((GRID - 1.0) / 0.3) ** 2)
    else:   # wide: half the mass at 0, rest spread to 6
        pi = np.where(GRID <= 6.0, 1.0, 0.0); pi[0] = pi.sum()
    pi = pi / pi.sum()
    kgam = 1.0
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); accV = 0.0; accVl = 0.0; nacc = 0
    hw = W / HB
    cens = cb < L_CUT
    for sw in range(sweeps):
        pri = np.exp(-0.5 * (logL / sigma) ** 2); pri /= pri.sum()
        if mode != "nolevel":
            jumps, ss2, ndraw = ffbs(c, step, lab == 0, binidx, phi, sbin, nsteps, Lq, pri, p,
                                     rng.uniform(size=D), rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx)
        msum = A.sum(0)
        logpi = np.log(np.maximum(pi, 1e-300))
        ET = np.ones((D, NT))
        if md == 0:
            for j in range(D):
                ET[j] = post_table(logpi, msum[j], NT)[0]
        elif md == 1:
            ET = (kgam + np.arange(NT)[None, :]) / (kgam + msum[:, None])
        gibbs(c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol, nch,
              rng.uniform(size=N), pchild, ET, cb, md, logpi, kgam, use_cm)
        # ---- M-step
        if mode != "nolevel":
            sigma = float(np.sqrt(ss2 / ndraw)); p = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lq[Lidx[i]] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        cidx = np.nonzero(cens)[0]
        Gfac = np.ones(N)
        Gfac[cidx] = [gcdf(cb[l], cpar[c[l]], gpar[c[l]]) for l in cidx]
        ml = A.sum(0)[c] * Gfac
        if md == 0:
            Nl = np.minimum(nch, 400)
            lw = logpi[None, :] + np.where(GRID[None, :] > 0, Nl[:, None] * np.log(np.where(GRID > 0, GRID, 1.0))[None, :],
                                           np.where(Nl[:, None] == 0, 0.0, -np.inf)) - GRID[None, :] * ml[:, None]
            lw -= lw.max(1, keepdims=True); w = np.exp(lw); w /= w.sum(1, keepdims=True)
            Enu = w @ GRID
            pi = w.mean(0)
        elif md == 1:
            Enu = (kgam + nch) / (kgam + ml)
            def nll(lk):
                kk = math.exp(lk)
                return -np.sum(gammaln(kk + nch) - gammaln(kk) + kk * np.log(kk / (kk + ml)) + nch * np.log(np.maximum(ml, 1e-300) / (kk + ml)))
            kgam = math.exp(minimize_scalar(nll, bounds=(math.log(0.05), math.log(200.0)), method="bounded").x)
        else:
            Enu = np.ones(N)
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() < 5:
                continue
            cj = c == j
            res = minimize(kernel_obj, np.log([cpar[j], gpar[j]]), args=(lagc[sel], cb[cj], Enu[cj]), method="L-BFGS-B",
                           bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))], options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        Gc = np.array([gcdf(cb[l], cpar[c[l]], gpar[c[l]]) for l in cidx])
        Mw = np.bincount(c, weights=Enu, minlength=D).astype(float)
        np.subtract.at(Mw, c[cidx], Enu[cidx] * (1.0 - Gc))
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc]), 1.0)
        A = cnt / np.maximum(Mw[None, :], 1e-12)
        fo = lab == 1; pf = par[fo]
        if use_cm:
            hist = np.bincount(nfol[bg], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
            pcount = hist / hist.sum()
            qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
            q = qc / qc.sum(1, keepdims=True)
            hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
            h = hb / hb.sum()
        else:
            pcount = np.r_[1.0, np.zeros(NMAX)]
        if md == 0:
            mu = float(pi @ GRID); V = float(pi @ GRID ** 2) / mu ** 2 - 1.0; Aeff = A * mu
        elif md == 1:
            V = 1.0 / kgam; Aeff = A
        else:
            V = 0.0; Aeff = A
        mlab = A.sum(0)[c]
        Vl = float((nch * (nch - 1)).sum() / (mlab ** 2).sum() - 1.0)
        if os.environ.get('TRACE') and sw % 25 == 0:
            print(sw, round(V, 3), round(Vl, 3), np.round(Aeff, 3).ravel().tolist(), file=sys.stderr, flush=True)
        if sw >= burn:
            accA += Aeff; accF += np.bincount(c, weights=pchild, minlength=D) / n; accV += V; accVl += Vl; nacc += 1
    A = accA / nacc; f = accF / nacc
    return dict(A=A.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=f.round(4).tolist(),
                V=round(accV / nacc, 4), V_labels=round(accVl / nacc, 4),
                c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(), pcount=pcount.round(3).tolist(),
                sigma=round(sigma, 3), dwell=round(DT / p, 1), kgam=round(kgam, 3))


if __name__ == "__main__":
    d, mode = sys.argv[1], sys.argv[2]
    sweeps = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    t_s = time.time()
    est = fit(d, mode, sweeps, seed)
    tr = json.load(open(f"{d}/truth.json"))
    At = np.asarray(tr["response_matrix"]); Ae = np.asarray(est["A"])
    out = dict(data=d, mode=mode, sweeps=sweeps, secs=round(time.time() - t_s, 1),
               maxA=round(float(np.abs(Ae - At).max()), 4), drho=round(est["rho"] - tr["spectral_radius"], 4),
               maxf=round(float(np.abs(np.asarray(est["f"]) - np.asarray(tr["response_fraction"])).max()), 4),
               V_true=round(tr["salience_variance"], 3), V=est["V"], V_labels=est["V_labels"], est=est)
    print(json.dumps(out))
