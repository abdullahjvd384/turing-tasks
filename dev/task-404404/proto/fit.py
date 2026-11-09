"""Prototype stochastic-EM fits for #404404 (kill-fast bench).

Modes
  plain    urgency fixed at 1 (linear Hawkes + co-evoked clusters + level): the size-biased per-call matrix
  gen1     two matrices: children of episode-opening calls (exogenous or co-evoked) vs children of responses; reports
           the first one (the first generation is an unbiased sample of the urgency law)
  episode  urgency per episode, shared by the whole subtree; moving a call moves its subtree between episodes
           (Neal 2000 algorithm 8 with one auxiliary value for a new episode); law on a grid, EM over episodes
Common parts: latent cause of every call (exogenous leader, co-evoked follower of a leader within 2 s, response to a
call within 600 s), Janossy cluster law, truncated-Lomax kernel per evoking species, 24-bin daily profile, level per
species as a Markov jump process on a log grid sampled by FFBS.

usage: python fit.py DATA_DIR MODE OUT.json [SWEEPS] [SEED] [START]     START: wide | narrow (urgency law start)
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

NSP = 3
SUPPORT = 600.0
WIN = 2.0
NB = 8
NMAX = 10
STEP = 60.0
NQ = 31
LR = 2.5
GRID = np.linspace(0.0, 3.0, 31)
DAY = 86400.0


@njit(cache=False)
def pairs(t):
    n = t.shape[0]
    ptr = np.zeros(n + 1, np.int64)
    lo = 0
    for k in range(n):
        while t[k] - t[lo] > SUPPORT:
            lo += 1
        ptr[k + 1] = ptr[k] + k - lo
    who = np.empty(ptr[n], np.int64); lag = np.empty(ptr[n])
    lo = 0; q = 0
    for k in range(n):
        while t[k] - t[lo] > SUPPORT:
            lo += 1
        for l in range(lo, k):
            who[q] = l; lag[q] = t[k] - t[l]; q += 1
    return ptr, who, lag


@njit(cache=False)
def dens(s, c, g):
    return (g / c) * (1.0 + s / c) ** (-(1.0 + g)) / (1.0 - (1.0 + SUPPORT / c) ** (-g))


@njit(cache=False)
def cdf(s, c, g):
    if s >= SUPPORT:
        return 1.0
    return (1.0 - (1.0 + s / c) ** (-g)) / (1.0 - (1.0 + SUPPORT / c) ** (-g))


@njit(cache=False)
def ffbs(sp, stepi, isroot, phi, sbin, nst, lv, prior, pj, u1, u2, path):
    nq = lv.shape[0]
    ll = np.log(lv)
    cnt = np.zeros((NSP, nst))
    for k in range(sp.shape[0]):
        if isroot[k]:
            cnt[sp[k], stepi[k]] += 1.0
    nj = 0.0; s2 = 0.0; nd = 0.0
    fw = np.empty((nst, nq))
    for i in range(NSP):
        for s in range(nst):
            e = phi[i, sbin[s]] * STEP
            mx = -1e300
            for q in range(nq):
                v = cnt[i, s] * ll[q] - lv[q] * e
                fw[s, q] = v
                mx = max(mx, v)
            tot = 0.0
            for q in range(nq):
                if s == 0:
                    fw[s, q] = math.exp(fw[s, q] - mx) * prior[q]
                else:
                    fw[s, q] = math.exp(fw[s, q] - mx) * ((1.0 - pj) * fw[s - 1, q] + pj * prior[q])
                tot += fw[s, q]
            for q in range(nq):
                fw[s, q] /= tot
        acc = 0.0; cur = nq - 1
        for q in range(nq):
            acc += fw[nst - 1, q]
            if u2[i, nst - 1] <= acc:
                cur = q; break
        path[i, nst - 1] = cur
        for s in range(nst - 2, -1, -1):
            st = (1.0 - pj) * fw[s, cur]; jp = pj * prior[cur]
            if u1[i, s] < jp / (jp + st):
                nj += 1.0; s2 += ll[cur] ** 2; nd += 1.0
                acc = 0.0; nxt = nq - 1
                for q in range(nq):
                    acc += fw[s, q]
                    if u2[i, s] <= acc:
                        nxt = q; break
                cur = nxt
            path[i, s] = cur
        s2 += ll[path[i, 0]] ** 2; nd += 1.0
    return nj, s2, nd


@njit(cache=False)
def root_of(k, lab, par):
    while lab[k] != 0:
        k = par[k]
    return k


@njit(cache=False)
def shift_up(a, lab, par, dn, dm, subN, subM):
    """Add (dn, dm) to the subtree totals of a and every ancestor of a."""
    while True:
        subN[a] += dn; subM[a] += dm
        if lab[a] == 0:
            return
        a = par[a]


@njit(cache=False)
def sweep(mode, sp, stepi, hbin, ptr, who, lag, lv, path, phi, A, AR, cpar, gpar, pc, qm, hh, lab, par, nfol,
          chc, subN, subM, expo, nur, grid, logpi, u, uaux, pchild):
    """One Gibbs sweep in time order. mode 0 plain, 1 gen1, 2 episode, 3 local (time-varying responsiveness)."""
    n = sp.shape[0]; hw = WIN / NB
    R = np.empty(NMAX)
    for m in range(NMAX):
        R[m] = (m + 1) * pc[m + 1] / max(pc[m], 1e-300)
    cdfp = np.cumsum(np.exp(logpi))
    w = np.empty(8192); kd = np.empty(8192, np.int64); wh = np.empty(8192, np.int64)
    for k in range(n):
        if lab[k] == 0 and nfol[k] > 0:
            pchild[k] = 0.0
            continue
        i = sp[k]
        naux = 1.0
        # ---- detach k (and its subtree) from its parent
        old = lab[k]
        if old != 0:
            p = par[k]
            if old == 1:
                nfol[p] -= 1
            else:
                chc[p, i] -= 1
            if mode == 2:
                shift_up(p, lab, par, -(subN[k] + (1 if old == 2 else 0)), -subM[k], subN, subM)
        if mode == 2:
            if old == 0:
                naux = nur[k]
            else:
                x = uaux[k] * cdfp[-1]; g = 0
                while g < grid.shape[0] - 1 and cdfp[g] < x:
                    g += 1
                naux = grid[g]
        # ---- factor of k's own children under the two parent types (gen1)
        lfe = 0.0; lfr = 0.0
        if mode == 1:
            for ii in range(NSP):
                if chc[k, ii] > 0:
                    lfe += chc[k, ii] * math.log(max(A[ii, i], 1e-300))
                    lfr += chc[k, ii] * math.log(max(AR[ii, i], 1e-300))
                lfe -= A[ii, i] * expo[k]
                lfr -= AR[ii, i] * expo[k]
            base_l = max(lfe, lfr)
            fe = math.exp(lfe - base_l); fr = math.exp(lfr - base_l)
        else:
            fe = 1.0; fr = 1.0
        # ---- candidate causes (log weights for the episode mode)
        m = 0
        lw0 = math.log(lv[path[i, stepi[k]]] * phi[i, hbin[k]] * pc[0])
        if mode == 2:
            if naux > 0.0:
                lw0 += subN[k] * math.log(naux) - naux * subM[k]
            elif subN[k] > 0:
                lw0 = -1e300
        elif mode == 1:
            lw0 += math.log(fe)
        w[0] = lw0; kd[0] = 0; wh[0] = -1; m = 1
        for q in range(ptr[k], ptr[k + 1]):
            if m >= 8190:
                break
            l = who[q]; j = sp[l]
            if mode == 2:
                r = root_of(l, lab, par); nv = nur[r]
                if nv > 0.0:
                    sub = subN[k] * math.log(nv) - nv * subM[k]
                else:
                    sub = 0.0 if subN[k] == 0 else -1e300
            elif mode == 3:
                nv = nur[l]; sub = 0.0
            else:
                nv = 1.0; sub = 0.0
            ac = AR[i, j] if (mode == 1 and lab[l] == 2) else A[i, j]
            if ac > 0.0 and nv > 0.0:
                v = math.log(ac * dens(lag[q], cpar[j], gpar[j]) * nv) + sub
                if mode == 1:
                    v += math.log(fr)
                w[m] = v; kd[m] = 2; wh[m] = l; m += 1
            if lag[q] <= WIN and lag[q] > 0.0 and lab[l] == 0 and nfol[l] < NMAX:
                b = min(int(lag[q] / hw), NB - 1)
                v = math.log(max(R[nfol[l]] * qm[j, i] * hh[b] / hw, 1e-300))
                if mode == 2:
                    nv2 = nur[l]
                    if nv2 > 0.0:
                        v += subN[k] * math.log(nv2) - nv2 * subM[k]
                    elif subN[k] > 0:
                        v = -1e300
                elif mode == 1:
                    v += math.log(fe)
                w[m] = v; kd[m] = 1; wh[m] = l; m += 1
        mx = -1e300
        for r in range(m):
            mx = max(mx, w[r])
        tot = 0.0; tch = 0.0
        for r in range(m):
            w[r] = math.exp(w[r] - mx) if w[r] > -1e299 else 0.0
            tot += w[r]
            if kd[r] == 2:
                tch += w[r]
        pchild[k] = tch / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += w[r]
            if x <= acc:
                s = r; break
        lab[k] = kd[s]; par[k] = wh[s]
        if kd[s] == 0:
            par[k] = -1
            if mode == 2:
                nur[k] = naux
        elif kd[s] == 1:
            nfol[wh[s]] += 1
        else:
            chc[wh[s], i] += 1
        if mode == 2 and kd[s] != 0:
            shift_up(wh[s], lab, par, subN[k] + (1 if kd[s] == 2 else 0), subM[k], subN, subM)


@njit(cache=False)
def rebuild_sub(lab, par, expo, subN, subM):
    n = lab.shape[0]
    for k in range(n):
        subN[k] = 0.0; subM[k] = expo[k]
    for k in range(n - 1, -1, -1):
        if lab[k] != 0:
            p = par[k]
            subN[p] += subN[k] + (1.0 if lab[k] == 2 else 0.0)
            subM[p] += subM[k]


@njit(cache=False)
def kobj(x, lags, cens, wts):
    c = math.exp(x[0]); g = math.exp(x[1])
    v = 0.0
    for s in lags:
        v += math.log(max(dens(s, c, g), 1e-300))
    M = 0.0
    for b in range(cens.shape[0]):
        M += wts[b] * cdf(cens[b], c, g)
    return -(v - lags.shape[0] * math.log(M))


def fit(data_dir, mode="episode", sweeps=300, seed=0, start="wide", verbose=False):
    t_start = time.time()
    width = float(mode.split(":")[1]) if mode.startswith("local") else 0.0
    exo_norm = mode.startswith("localx")
    md = {"plain": 0, "gen1": 1, "episode": 2}.get(mode, 3)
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
    A = np.full((NSP, NSP), 0.08); AR = A.copy(); cpar = np.full(NSP, 6.0); gpar = np.full(NSP, 1.0)
    pc = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    qm = np.full((NSP, NSP), 1.0 / NSP); hh = np.full(NB, 1.0 / NB)
    phi = np.repeat((0.5 * cnt_sp / T)[:, None], 24, 1)
    sig = 0.5; pj = 1.0 - math.exp(-STEP / 1800.0)
    lv = np.exp(np.linspace(-LR, LR, NQ))
    if start == "wide":
        pi = np.ones(len(GRID)); pi[0] = 3.0
    else:
        pi = np.exp(-0.5 * ((GRID - 1.0) / 0.1) ** 2) + 1e-6
    pi /= pi.sum()
    lab = np.zeros(n, np.int64); par = np.full(n, -1, np.int64); nfol = np.zeros(n, np.int64)
    chc = np.zeros((n, NSP), np.int64)
    subN = np.zeros(n); subM = np.zeros(n)
    nur = np.ones(n)
    path = np.zeros((NSP, nst), np.int64)
    pchild = np.zeros(n)
    hist = []
    for it in range(sweeps):
        prior = np.exp(-0.5 * (np.log(lv) / sig) ** 2); prior /= prior.sum()
        nj, s2, nd = ffbs(sp, stepi, lab == 0, phi, sbin, nst, lv, prior, pj, rng.random((NSP, nst)),
                          rng.random((NSP, nst)), path)
        Gc = np.array([cdf(cens[k], cpar[sp[k]], gpar[sp[k]]) for k in range(n)]) if it % 5 == 0 or it < 3 else Gc
        expo = A.sum(0)[sp] * Gc
        if md == 2:
            rebuild_sub(lab, par, expo, subN, subM)
        logpi = np.log(np.maximum(pi, 1e-300))
        sweep(md, sp, stepi, hbin, ptr, who, lag, lv, path, phi, A, AR, cpar, gpar, pc, qm, hh, lab, par, nfol, chc,
              subN, subM, Gc, nur, GRID, logpi, rng.random(n), rng.random(n), pchild)
        # ---- M-step
        sig = float(math.sqrt(s2 / nd)); pj = min(max(nj / ((nst - 1) * NSP), 1e-6), 0.5)
        root = lab == 0
        num = np.zeros((NSP, 24)); np.add.at(num, (sp[root], hbin[root]), 1.0)
        den = np.zeros((NSP, 24))
        for i in range(NSP):
            np.add.at(den[i], sbin, lv[path[i]] * STEP)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        resp = lab == 2; pr = par[resp]
        if md == 2:
            roots = np.nonzero(root)[0]
            rebuild_sub(lab, par, expo, subN, subM)
            with np.errstate(divide="ignore"):
                lg = np.where(GRID > 0, np.log(np.where(GRID > 0, GRID, 1.0)), 0.0)
            lw = logpi[None, :] + subN[roots, None] * lg[None, :] - GRID[None, :] * subM[roots, None]
            lw[:, 0] = np.where(subN[roots] == 0, logpi[0] - 0.0, -np.inf)
            lw -= lw.max(1, keepdims=True)
            wpost = np.exp(lw); wpost /= wpost.sum(1, keepdims=True)
            pi = wpost.mean(0)
            # fresh urgency per episode for the next sweep
            cdfw = np.cumsum(wpost, 1)
            pick = (cdfw < rng.random(len(roots))[:, None]).sum(1)
            nur[roots] = GRID[np.minimum(pick, len(GRID) - 1)]
            enu_root = np.zeros(n); enu_root[roots] = wpost @ GRID
            # urgency of every call = its episode's posterior mean
            rid = np.arange(n)
            for k in range(n):
                if lab[k] != 0:
                    rid[k] = rid[par[k]]
            wcall = enu_root[rid]
        elif md == 3:
            # time-varying responsiveness r(t): Gaussian-smoothed responses over the responses expected at r = 1,
            # normalised to time mean 1 (A is then the matrix at the time-average responsiveness)
            from scipy.ndimage import gaussian_filter1d
            nresp = chc.sum(1).astype(float)
            ex1 = A.sum(0)[sp] * Gc
            num = gaussian_filter1d(np.bincount(stepi, weights=nresp, minlength=nst).astype(float), width / STEP)
            den = gaussian_filter1d(np.bincount(stepi, weights=ex1, minlength=nst).astype(float), width / STEP)
            rg = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 1.0)
            rg = np.maximum(rg, 1e-3)
            rg /= (rg[stepi[root]].mean() if exo_norm else rg.mean())
            nur[:] = rg[stepi]
            wcall = nur.copy()
            loc_v = (float(rg.var()), float(nur[root].var() / nur[root].mean() ** 2))
        else:
            wcall = np.ones(n)
        for j in range(NSP):
            sel = sp[pr] == j
            if sel.sum() < 5:
                continue
            cj = sp == j
            res = minimize(kobj, np.log([cpar[j], gpar[j]]), args=(t[resp][sel] - t[pr][sel], cens[cj], wcall[cj]),
                           method="L-BFGS-B", bounds=[(math.log(2.0), math.log(20.0)), (math.log(.7), math.log(1.5))],
                           options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        Gc = np.array([cdf(cens[k], cpar[sp[k]], gpar[sp[k]]) for k in range(n)])
        cnt = np.zeros((NSP, NSP))
        if md == 1:
            gen0 = lab[pr] != 2
            np.add.at(cnt, (sp[resp][gen0], sp[pr][gen0]), 1.0)
            cntR = np.zeros((NSP, NSP)); np.add.at(cntR, (sp[resp][~gen0], sp[pr][~gen0]), 1.0)
            e0 = lab != 2
            A = cnt / np.maximum(np.bincount(sp[e0], weights=Gc[e0], minlength=NSP)[None, :], 1e-12)
            AR = cntR / np.maximum(np.bincount(sp[~e0], weights=Gc[~e0], minlength=NSP)[None, :], 1e-12)
            A = np.maximum(A, 1e-6); AR = np.maximum(AR, 1e-6)
        else:
            np.add.at(cnt, (sp[resp], sp[pr]), 1.0)
            A = cnt / np.maximum(np.bincount(sp, weights=wcall * Gc, minlength=NSP)[None, :], 1e-12)
            A = np.maximum(A, 1e-6)
        fo = lab == 1; pf = par[fo]
        hc = np.bincount(nfol[root], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pc = hc / hc.sum()
        qc = np.zeros((NSP, NSP)); np.add.at(qc, (sp[pf], sp[fo]), 1.0); qc += 0.5
        qm = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / (WIN / NB)).astype(int), NB - 1), minlength=NB).astype(float) + 0.5
        hh = hb / hb.sum()
        mu = float(pi @ GRID) if md == 2 else 1.0
        V = float(pi @ GRID ** 2) / mu ** 2 - 1.0 if md == 2 else (loc_v[0] if md == 3 else 0.0)
        Vx = loc_v[1] if md == 3 else V
        f = np.bincount(sp, weights=pchild, minlength=NSP) / cnt_sp
        hist.append((A * mu, f, V, Vx))
        if verbose and it % 20 == 0:
            Am = A * mu
            print(it, round(time.time() - t_start, 1), np.round(Am, 3).tolist(), np.round(f, 3).tolist(), round(V, 3), flush=True)
    half = hist[len(hist) // 2:]
    Ah = sum(h[0] for h in half) / len(half); fh = sum(h[1] for h in half) / len(half)
    Vh = sum(h[2] for h in half) / len(half)
    Vxh = sum(h[3] for h in half) / len(half)
    return dict(mode=mode, A=Ah.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(Ah)))), f=fh.round(4).tolist(),
                V=round(Vh, 4), V_exo=round(Vxh, 4), c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(), sweeps=len(hist),
                seconds=round(time.time() - t_start, 1), AR=AR.round(4).tolist() if md == 1 else None,
                law=pi.round(4).tolist() if md == 2 else None)


if __name__ == "__main__":
    a = sys.argv[1:]
    res = fit(a[0], a[1], int(a[3]) if len(a) > 3 else 300, int(a[4]) if len(a) > 4 else 0,
              a[5] if len(a) > 5 else "wide", verbose=True)
    with open(a[2], "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res))
