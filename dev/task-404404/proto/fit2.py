"""Prototype reference for #404404 candidate 6: finite listener pools with per-call salience.

Answers of species i to a species-j call l with salience nu: each of M_ij = L_i - [i == j] listeners answers at most once,
with probability nu q_ij, at a truncated-Lomax delay g_j. Salience i.i.d. per call with a law pi on a grid (EM over calls).
Stochastic EM over every call's cause (exogenous leader / co-evoked follower / answer to a call within 600 s) with the
salience collapsed: making k (species i) an answer of l multiplies the likelihood by
    E_post[ (M_ij - n_il) nu q_ij g_j(lag) / (1 - nu q_ij G_l) ],
the posterior taken over nu given l's other answers (n_il' for every species) and its censoring G_l. Level, daily profile
and co-evoked clusters as in fit.py. L_i in {1, 2, 3} chosen by profile likelihood every 20 sweeps (or fixed: --L 1,2,3).

usage: python fit2.py DATA_DIR OUT.json [SWEEPS] [SEED] [L|auto] [START]
"""
import json
import math
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

from fit import DAY, NB, NMAX, NQ, LR, NSP, STEP, SUPPORT, WIN, cdf, dens, ffbs, kobj, pairs

NG = 33
GRID = np.linspace(0.0, 3.2, NG)
PMAX = 0.995
INNER = int(os.environ.get('FIT2_INNER', '25'))


@njit(cache=False)
def logpost(lpi, grid, q, M, n, Gl, j, out):
    """out[g] = log pi_g + sum_i n_i log(nu_g q_ij) + (M_ij - n_i) log(1 - nu_g q_ij G_l); returns max."""
    mx = -1e300
    for g in range(grid.shape[0]):
        v = lpi[g]
        nu = grid[g]
        for i in range(NSP):
            if M[i, j] == 0:
                continue
            p = nu * q[i, j]
            if n[i] > 0:
                if p <= 0.0:
                    v = -1e300
                    break
                v += n[i] * math.log(p)
            if M[i, j] - n[i] > 0:
                r = 1.0 - min(p * Gl, PMAX)
                v += (M[i, j] - n[i]) * math.log(r)
        out[g] = v
        if v > mx:
            mx = v
    return mx


@njit(cache=False)
def ratio_table(q, M, lpi, grid):
    """tab[j, n0, n1, n2, i] = E_post[nu q_ij / (1 - nu q_ij)] for an uncensored call of species j with answer counts n."""
    G = grid.shape[0]
    tab = np.zeros((NSP, 4, 4, 4, NSP)); lp = np.empty(G); nv = np.zeros(NSP, np.int64)
    for j in range(NSP):
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    nv[0] = a; nv[1] = b; nv[2] = c
                    if a > M[0, j] or b > M[1, j] or c > M[2, j]:
                        continue
                    mx = logpost(lpi, grid, q, M, nv, 1.0, j, lp)
                    if mx < -1e299:
                        continue
                    for i in range(NSP):
                        s0 = 0.0; s1 = 0.0
                        for g in range(G):
                            if lp[g] < -1e299:
                                continue
                            e = math.exp(lp[g] - mx)
                            p = grid[g] * q[i, j]
                            s0 += e; s1 += e * p / (1.0 - min(p, PMAX))
                        tab[j, a, b, c, i] = s1 / s0
    return tab


@njit(cache=False)
def sweep(sp, stepi, hbin, ptr, who, lag, lv, path, phi, q, M, cpar, gpar, pc, qm, hh, lab, par, nfol, cnt, Gc,
          grid, lpi, u, pchild, tab):
    n = sp.shape[0]; hw = WIN / NB; G = grid.shape[0]
    R = np.empty(NMAX)
    for m in range(NMAX):
        R[m] = (m + 1) * pc[m + 1] / max(pc[m], 1e-300)
    w = np.empty(8192); kd = np.empty(8192, np.int64); wh = np.empty(8192, np.int64)
    lp = np.empty(G); nv = np.zeros(NSP, np.int64)
    for k in range(n):
        if lab[k] == 0 and nfol[k] > 0:
            pchild[k] = 0.0
            continue
        i = sp[k]
        if lab[k] == 1:
            nfol[par[k]] -= 1
        elif lab[k] == 2:
            cnt[par[k], i] -= 1
        w[0] = lv[path[i, stepi[k]]] * phi[i, hbin[k]] * pc[0]; kd[0] = 0; wh[0] = -1
        m = 1; tot = w[0]; tch = 0.0
        for qq in range(ptr[k], ptr[k + 1]):
            if m >= 8190:
                break
            l = who[qq]; j = sp[l]
            free = M[i, j] - cnt[l, i]
            if free > 0 and q[i, j] > 0.0:
                if Gc[l] >= 1.0:
                    rt = tab[j, cnt[l, 0], cnt[l, 1], cnt[l, 2], i]
                else:
                    for ii in range(NSP):
                        nv[ii] = cnt[l, ii]
                    mx = logpost(lpi, grid, q, M, nv, Gc[l], j, lp)
                    s0 = 0.0; s1 = 0.0
                    for g in range(G):
                        if lp[g] < -1e299:
                            continue
                        e = math.exp(lp[g] - mx)
                        p = grid[g] * q[i, j]
                        s0 += e
                        s1 += e * p / (1.0 - min(p * Gc[l], PMAX))
                    rt = s1 / s0
                v = free * dens(lag[qq], cpar[j], gpar[j]) * rt
                w[m] = v; kd[m] = 2; wh[m] = l; tot += v; tch += v; m += 1
            if lag[qq] <= WIN and lag[qq] > 0.0 and lab[l] == 0 and nfol[l] < NMAX:
                b = min(int(lag[qq] / hw), NB - 1)
                v = R[nfol[l]] * qm[j, i] * hh[b] / hw
                w[m] = v; kd[m] = 1; wh[m] = l; tot += v; m += 1
        pchild[k] = tch / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += w[r]
            if x <= acc:
                s = r; break
        lab[k] = kd[s]; par[k] = wh[s]
        if kd[s] == 1:
            nfol[wh[s]] += 1
        elif kd[s] == 2:
            cnt[wh[s], i] += 1


@njit(cache=False)
def loglik_matrix(sp, cnt, Gc, q, M, grid):
    """Per-call log-likelihood of its answer counts on the salience grid (no prior)."""
    n = sp.shape[0]; G = grid.shape[0]
    LL = np.empty((n, G)); zero = np.zeros(G); nv = np.zeros(NSP, np.int64); lp = np.empty(G)
    for l in range(n):
        for ii in range(NSP):
            nv[ii] = cnt[l, ii]
        logpost(zero, grid, q, M, nv, Gc[l], sp[l], lp)
        for g in range(G):
            LL[l, g] = lp[g]
    return LL


@njit(cache=False)
def posteriors(sp, cnt, Gc, q, M, lpi, grid):
    n = sp.shape[0]; G = grid.shape[0]
    W = np.empty((n, G)); lp = np.empty(G); nv = np.zeros(NSP, np.int64)
    for l in range(n):
        for ii in range(NSP):
            nv[ii] = cnt[l, ii]
        mx = logpost(lpi, grid, q, M, nv, Gc[l], sp[l], lp)
        s = 0.0
        for g in range(G):
            e = math.exp(lp[g] - mx) if lp[g] > -1e299 else 0.0
            W[l, g] = e; s += e
        for g in range(G):
            W[l, g] /= s
    return W


def q_mstep(nij, Mij, W, Gl, qmax):
    """MLE of the per-listener probability: sum_l [n_l/q - sum_g W_lg (M - n_l) nu_g G_l / (1 - nu_g q G_l)] = 0."""
    if Mij == 0:
        return 0.0
    rest = (Mij - nij).astype(float)
    N = nij.sum()
    unc = Gl >= 1.0
    S = (W[unc] * rest[unc, None]).sum(0)
    Wc, rc, Gcc = W[~unc], rest[~unc], Gl[~unc]
    def score(qv):
        p = np.minimum(GRID * qv, PMAX)
        v = N / qv - (S * GRID / (1.0 - p)).sum()
        if len(Gcc):
            pc_ = np.minimum(GRID[None, :] * qv * Gcc[:, None], PMAX)
            v -= (Wc * rc[:, None] * GRID[None, :] * Gcc[:, None] / (1.0 - pc_)).sum()
        return v
    lo, hi = 1e-7, qmax
    if score(hi) > 0:
        return hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def loglik_species(i, Lc, sp, cnt, W, Gc, q_of, qmax):
    """Expected complete-data log-likelihood of the species-i answers under L_i = Lc (q re-fitted)."""
    tot = 0.0
    qs = np.zeros(NSP)
    for j in range(NSP):
        Mij = Lc - (1 if i == j else 0)
        sel = sp == j
        nij = cnt[sel, i]
        if nij.max() > Mij:
            return -np.inf, None
        if Mij == 0:
            continue
        qv = q_mstep(nij, Mij, W[sel], Gc[sel], qmax)
        qs[j] = qv
        p = np.minimum(GRID[None, :] * qv * Gc[sel][:, None], PMAX)
        with np.errstate(divide="ignore", invalid="ignore"):
            lnp = np.where(GRID[None, :] > 0, np.log(np.maximum(GRID[None, :] * qv, 1e-300)), -np.inf)
            term = np.where(nij[:, None] > 0, nij[:, None] * lnp, 0.0) + (Mij - nij)[:, None] * np.log(1.0 - p)
        term = np.where(np.isfinite(term), term, -1e6)
        comb = np.array([math.lgamma(Mij + 1) - math.lgamma(Mij - x + 1) for x in range(Mij + 1)])[nij]
        tot += (W[sel] * term).sum() + comb.sum()
    return tot, qs


def fit(data_dir, sweeps=300, seed=0, Lspec="auto", start="wide", verbose=False):
    t_start = time.time()
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/calls.csv"); rc = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rc["start"].iloc[0]), float(rc["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; sp = ev["species"].to_numpy(np.int64)
    n = len(t); T = t1 - t0
    nst = int(T / STEP)
    stepi = np.minimum((t / STEP).astype(np.int64), nst - 1)
    hbin = (((t + t0) % DAY) / 3600.0).astype(np.int64) % 24
    sbin = ((((np.arange(nst) + 0.5) * STEP + t0) % DAY) / 3600.0).astype(np.int64) % 24
    cens = T - t
    ptr, who, lag = pairs(t)
    cnt_sp = np.bincount(sp, minlength=NSP).astype(float)
    auto = Lspec == "auto"
    L = np.array([3, 3, 3]) if auto else np.array([int(x) for x in Lspec.split(",")])
    M = np.array([[L[i] - (1 if i == j else 0) for j in range(NSP)] for i in range(NSP)], np.int64)
    q = np.where(M > 0, 0.08 / np.maximum(M, 1), 0.0)
    cpar = np.full(NSP, 6.0); gpar = np.full(NSP, 1.0)
    pc = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    qm = np.full((NSP, NSP), 1.0 / NSP); hh = np.full(NB, 1.0 / NB)
    phi = np.repeat((0.5 * cnt_sp / T)[:, None], 24, 1)
    sig = 0.5; pj = 1.0 - math.exp(-STEP / 1800.0)
    lv = np.exp(np.linspace(-LR, LR, NQ))
    if start == "wide":          # high dispersion: half the mass at 0, the rest uniform on the grid
        pi = np.ones(NG); pi[0] = NG - 1.0
    elif start == "low":         # low dispersion: uniform on [0.5, 1.5]
        pi = ((GRID >= 0.5) & (GRID <= 1.5)).astype(float) + 1e-6
    else:                        # near-Poisson
        pi = np.exp(-0.5 * ((GRID - 1.0) / 0.1) ** 2) + 1e-6
    pi /= pi.sum()
    lab = np.zeros(n, np.int64); par = np.full(n, -1, np.int64); nfol = np.zeros(n, np.int64)
    cnt = np.zeros((n, NSP), np.int64)
    path = np.zeros((NSP, nst), np.int64)
    pchild = np.zeros(n)
    Gc = np.array([cdf(cens[k], cpar[sp[k]], gpar[sp[k]]) for k in range(n)])
    hist = []; Lhist = []
    for it in range(sweeps):
        prior = np.exp(-0.5 * (np.log(lv) / sig) ** 2); prior /= prior.sum()
        nj, s2, nd = ffbs(sp, stepi, lab == 0, phi, sbin, nst, lv, prior, pj, rng.random((NSP, nst)),
                          rng.random((NSP, nst)), path)
        lpi = np.log(np.maximum(pi, 1e-300))
        tab = ratio_table(q, M, lpi, GRID)
        sweep(sp, stepi, hbin, ptr, who, lag, lv, path, phi, q, M, cpar, gpar, pc, qm, hh, lab, par, nfol, cnt, Gc,
              GRID, lpi, rng.random(n), pchild, tab)
        # ---- M-step
        sig = float(math.sqrt(s2 / nd)); pj = min(max(nj / ((nst - 1) * NSP), 1e-6), 0.5)
        root = lab == 0
        num = np.zeros((NSP, 24)); np.add.at(num, (sp[root], hbin[root]), 1.0)
        den = np.zeros((NSP, 24))
        for i in range(NSP):
            np.add.at(den[i], sbin, lv[path[i]] * STEP)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        LL = loglik_matrix(sp, cnt, Gc, q, M, GRID)
        LL = np.where(LL < -1e299, -np.inf, LL)
        for _ in range(INNER):
            W = LL + np.log(np.maximum(pi, 1e-300))[None, :]
            W -= W.max(1, keepdims=True); W = np.exp(W); W /= W.sum(1, keepdims=True)
            pi = W.mean(0)
        top = GRID[np.nonzero(pi > 1e-5)[0].max()]
        qmax = PMAX / max(top, 1e-9)
        if auto and it >= 20 and it % 20 == 0:
            for i in range(NSP):
                best = None
                for Lc in (1, 2, 3):
                    ll, qs = loglik_species(i, Lc, sp, cnt, W, Gc, None, qmax)
                    if best is None or ll > best[0]:
                        best = (ll, Lc, qs)
                L[i] = best[1]
            M = np.array([[L[i] - (1 if i == j else 0) for j in range(NSP)] for i in range(NSP)], np.int64)
        for i in range(NSP):
            for j in range(NSP):
                sel = sp == j
                q[i, j] = q_mstep(cnt[sel, i], M[i, j], W[sel], Gc[sel], qmax) if M[i, j] > 0 else 0.0
        resp = lab == 2; pr = par[resp]
        Enu = W @ GRID
        for j in range(NSP):
            sel = sp[pr] == j
            if sel.sum() < 5:
                continue
            cj = sp == j
            res = minimize(kobj, np.log([cpar[j], gpar[j]]), args=(t[resp][sel] - t[pr][sel], cens[cj], Enu[cj]),
                           method="L-BFGS-B", bounds=[(math.log(2.0), math.log(20.0)), (math.log(.7), math.log(1.5))],
                           options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        Gc = np.array([cdf(cens[k], cpar[sp[k]], gpar[sp[k]]) for k in range(n)])
        fo = lab == 1; pf = par[fo]
        hc = np.bincount(nfol[root], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pc = hc / hc.sum()
        qc = np.zeros((NSP, NSP)); np.add.at(qc, (sp[pf], sp[fo]), 1.0); qc += 0.5
        qm = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / (WIN / NB)).astype(int), NB - 1), minlength=NB).astype(float) + 0.5
        hh = hb / hb.sum()
        mu = float(pi @ GRID)
        A = M * q * mu
        V = float(pi @ GRID ** 2) / mu ** 2 - 1.0
        f = np.bincount(sp, weights=pchild, minlength=NSP) / cnt_sp
        hist.append((A, f, V)); Lhist.append(L.copy())
        if verbose and it % 20 == 0:
            print(it, round(time.time() - t_start, 1), np.round(A, 3).tolist(), np.round(f, 3).tolist(), round(V, 3),
                  L.tolist(), flush=True)
    half = hist[len(hist) // 2:]
    Ah = sum(h[0] for h in half) / len(half); fh = sum(h[1] for h in half) / len(half)
    Vh = sum(h[2] for h in half) / len(half)
    return dict(mode="listen", A=Ah.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(Ah)))), f=fh.round(4).tolist(),
                V=round(Vh, 4), L=L.tolist(), c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(), sweeps=len(hist),
                seconds=round(time.time() - t_start, 1), law=pi.round(4).tolist())


if __name__ == "__main__":
    a = sys.argv[1:]
    res = fit(a[0], int(a[2]) if len(a) > 2 else 300, int(a[3]) if len(a) > 3 else 0, a[4] if len(a) > 4 else "auto",
              a[5] if len(a) > 5 else "wide", verbose=True)
    with open(a[1], "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res))
