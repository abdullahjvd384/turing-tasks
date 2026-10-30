"""Prototype fits for the duty-cycled Hawkes design.

modes:
  naive  Hawkes + Markov-jump level on the recorded windows, intensity from recorded calls only
  trim   naive, but only calls (and exposure) at least X s after the window start enter the likelihood
  ref    stochastic EM with the unrecorded calls in the gaps as latent events (MH with forward-simulation
         proposals from the conditional prior), then Gibbs labels over all calls, FFBS level, M-step

usage: python fit.py DIR MODE [--x 120] [--sweeps 300] [--seed 0]
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

D = 3
L_CUT = 600.0
DAY = 86400.0
DT = 60.0
K = 24
Q = 41
LOG_RANGE = 3.0
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
CAP = 256


@njit(cache=False)
def gdens(s, cc, gg):
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (gg / cc) * (1.0 + s / cc) ** (-(1.0 + gg)) / z


@njit(cache=False)
def gcdf(s, cc, gg):
    if s <= 0.0:
        return 0.0
    if s >= L_CUT:
        return 1.0
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (1.0 - (1.0 + s / cc) ** (-gg)) / z


@njit(cache=False)
def ginv(u, cc, gg):
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return cc * ((1.0 - u * z) ** (-1.0 / gg) - 1.0)


@njit(cache=False)
def make_pairs(t):
    N = t.shape[0]
    kptr = np.zeros(N + 1, np.int64); ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        kptr[k + 1] = kptr[k] + (k - ptr)
    pl = np.zeros(kptr[N], np.int64); lag = np.zeros(kptr[N])
    idx = 0; ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        for l in range(ptr, k):
            pl[idx] = l; lag[idx] = t[k] - t[l]; idx += 1
    return kptr, pl, lag


@njit(cache=False)
def ffbs(c, step, isbg, expo, phi, sbin, nsteps, Lq, pri, p, u_jump, u_pick, Lidx):
    Qn = Lq.shape[0]
    logL = np.log(Lq)
    cnt = np.zeros((D, nsteps))
    for k in range(c.shape[0]):
        if isbg[k]:
            cnt[c[k], step[k]] += 1.0
    jumps = 0.0; ss2 = 0.0; ndraw = 0.0
    al = np.zeros((nsteps, Qn))
    for i in range(D):
        for t in range(nsteps):
            Ph = phi[i, sbin[t]] * expo[t]
            mx = -1e300
            for q in range(Qn):
                v = cnt[i, t] * logL[q] - Lq[q] * Ph
                al[t, q] = v
                if v > mx:
                    mx = v
            for q in range(Qn):
                al[t, q] = np.exp(al[t, q] - mx)
        tot = 0.0
        for q in range(Qn):
            al[0, q] *= pri[q]; tot += al[0, q]
        for q in range(Qn):
            al[0, q] /= tot
        for t in range(1, nsteps):
            tot = 0.0
            for q in range(Qn):
                al[t, q] *= (1.0 - p) * al[t - 1, q] + p * pri[q]; tot += al[t, q]
            for q in range(Qn):
                al[t, q] /= tot
        u = u_pick[i, nsteps - 1]; acc = 0.0; cur = Qn - 1
        for q in range(Qn):
            acc += al[nsteps - 1, q]
            if u <= acc:
                cur = q; break
        Lidx[i, nsteps - 1] = cur
        for t in range(nsteps - 2, -1, -1):
            stay = (1.0 - p) * al[t, cur]
            jmp = p * pri[cur]
            if u_jump[i, t] < jmp / (jmp + stay):
                jumps += 1.0; ss2 += logL[cur] ** 2; ndraw += 1.0
                u = u_pick[i, t]; acc = 0.0; nq = Qn - 1
                for q in range(Qn):
                    acc += al[t, q]
                    if u <= acc:
                        nq = q; break
                cur = nq
            Lidx[i, t] = cur
        ss2 += logL[Lidx[i, 0]] ** 2; ndraw += 1.0
    return jumps, ss2, ndraw


@njit(cache=False)
def gibbs(c, step, binidx, scored, kptr, pl, lag, Lq, Lidx, phi, A, cpar, gpar, lab, par, u, pchild):
    N = c.shape[0]
    wbuf = np.zeros(8192); who = np.zeros(8192, np.int64)
    for k in range(N):
        if not scored[k]:
            lab[k] = -1; par[k] = -1; pchild[k] = 0.0
            continue
        i = c[k]
        wbuf[0] = Lq[Lidx[i, step[k]]] * phi[i, binidx[k]]; who[0] = -1
        tot = wbuf[0]; m = 1
        for pp in range(kptr[k], kptr[k + 1]):
            l = pl[pp]; j = c[l]
            v = A[i, j] * gdens(lag[pp], cpar[j], gpar[j])
            wbuf[m] = v; who[m] = l; tot += v; m += 1
        pchild[k] = (tot - wbuf[0]) / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += wbuf[r]
            if x <= acc:
                s = r; break
        if s == 0:
            lab[k] = 0; par[k] = -1
        else:
            lab[k] = 1; par[k] = who[s]


@njit(cache=False)
def piece_mass(t, lo_ptr, plo, phi_, cc, gg, out, cj, j):
    """Sum over events of species j of the kernel mass over their exposure pieces (relative lags)."""
    tot = 0.0
    for k in range(t.shape[0]):
        if cj[k] != j:
            continue
        for r in range(lo_ptr[k], lo_ptr[k + 1]):
            tot += gcdf(phi_[r], cc, gg) - gcdf(plo[r], cc, gg)
    return tot


@njit(cache=False)
def kernel_obj_nb(x, lags_j, t, lo_ptr, plo, phi_, cj, j):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for s in lags_j:
        v += np.log(max(gdens(s, cc, gg), 1e-300))
    M = piece_mass(t, lo_ptr, plo, phi_, cc, gg, np.zeros(1), cj, j)
    return -(v - lags_j.shape[0] * np.log(max(M, 1e-300)))


def exposure_pieces(t, ws, we, x0, full_T=None):
    """For each event, the lag pieces [lo, hi] within 600 s after it that are exposed."""
    lo_ptr = [0]; plo = []; phi_ = []
    for tk in t:
        if full_T is not None:
            plo.append(0.0); phi_.append(min(L_CUT, full_T - tk))
        else:
            a = np.searchsorted(we, tk, side="right")
            while a < len(ws) and ws[a] + x0 < tk + L_CUT:
                lo = max(ws[a] + x0, tk) - tk; hi = min(we[a], tk + L_CUT) - tk
                if hi > lo:
                    plo.append(lo); phi_.append(hi)
                a += 1
        lo_ptr.append(len(plo))
    return np.asarray(lo_ptr, np.int64), np.asarray(plo), np.asarray(phi_)


# ----------------------------------------------------------------------------- latent gaps (ref mode)

@njit(cache=False)
def nb_seed(s):
    np.random.seed(s)


@njit(cache=False)
def gap_sweep(seg_a, seg_b, seg_obs, optr, ot, oc, lat_t, lat_c, lat_n, Lq, Lidx, phi, A, cpar, gpar, T, accept):
    """MH update of every gap's latent calls (independence proposal from the conditional prior)."""
    nseg = seg_a.shape[0]
    colsum = np.zeros(D)
    for j in range(D):
        for i in range(D):
            colsum[j] += A[i, j]
    pt = np.zeros(4 * CAP + 4096); pc = np.zeros(4 * CAP + 4096, np.int64)
    nt = np.zeros(CAP); nc = np.zeros(CAP, np.int64)
    ft = np.zeros(8192); fc = np.zeros(8192, np.int64)
    for s in range(nseg):
        if seg_obs[s]:
            continue
        a = seg_a[s]; b = seg_b[s]
        # ---- past events in [a - 600, a)
        npast = 0
        s2 = s - 1
        while s2 >= 0 and seg_b[s2] > a - L_CUT:
            if seg_obs[s2]:
                for r in range(optr[s2], optr[s2 + 1]):
                    if ot[r] >= a - L_CUT:
                        pt[npast] = ot[r]; pc[npast] = oc[r]; npast += 1
            else:
                for r in range(lat_n[s2]):
                    if lat_t[s2, r] >= a - L_CUT:
                        pt[npast] = lat_t[s2, r]; pc[npast] = lat_c[s2, r]; npast += 1
            s2 -= 1
        # ---- proposal
        nn = 0; over = False
        st0 = int(a // DT); st1 = int(np.ceil(b / DT))
        for st in range(st0, st1):
            lo = max(a, st * DT); hi = min(b, (st + 1) * DT)
            if hi <= lo:
                continue
            hb = int(((st * DT) % DAY) / 3600.0) % K
            for i in range(D):
                lam = Lq[Lidx[i, st]] * phi[i, hb] * (hi - lo)
                m = np.random.poisson(lam)
                for r in range(m):
                    if nn >= CAP:
                        over = True; break
                    nt[nn] = lo + np.random.uniform(0.0, 1.0) * (hi - lo); nc[nn] = i; nn += 1
        for r in range(npast):
            j = pc[r]; x = pt[r]
            G0 = gcdf(a - x, cpar[j], gpar[j]); G1 = gcdf(b - x, cpar[j], gpar[j])
            for i in range(D):
                m = np.random.poisson(A[i, j] * (G1 - G0))
                for q in range(m):
                    if nn >= CAP:
                        over = True; break
                    u = G0 + np.random.uniform(0.0, 1.0) * (G1 - G0)
                    nt[nn] = x + ginv(u, cpar[j], gpar[j]); nc[nn] = i; nn += 1
        head = 0
        while head < nn and not over:
            x = nt[head]; j = nc[head]; head += 1
            G1 = gcdf(b - x, cpar[j], gpar[j])
            for i in range(D):
                m = np.random.poisson(A[i, j] * G1)
                for q in range(m):
                    if nn >= CAP:
                        over = True; break
                    u = np.random.uniform(0.0, 1.0) * G1
                    nt[nn] = x + ginv(u, cpar[j], gpar[j]); nc[nn] = i; nn += 1
        if over:
            continue
        # ---- future events in [b, b + 600)
        nf = 0
        s2 = s + 1
        while s2 < nseg and seg_a[s2] < b + L_CUT:
            if seg_obs[s2]:
                for r in range(optr[s2], optr[s2 + 1]):
                    if ot[r] < b + L_CUT and nf < 8192:
                        ft[nf] = ot[r]; fc[nf] = oc[r]; nf += 1
            else:
                for r in range(lat_n[s2]):
                    if lat_t[s2, r] < b + L_CUT and nf < 8192:
                        ft[nf] = lat_t[s2, r]; fc[nf] = lat_c[s2, r]; nf += 1
            s2 += 1
        # ---- log acceptance ratio
        la = 0.0
        for r in range(nf):
            x = ft[r]; i = fc[r]
            # full intensity with the old gap content: events in [x - 600, x)
            lam = Lq[Lidx[i, int(x // DT)]] * phi[i, int((x % DAY) / 3600.0) % K]
            s3 = s - 1
            while s3 >= 0 and seg_b[s3] > x - L_CUT:
                if seg_obs[s3]:
                    for q in range(optr[s3], optr[s3 + 1]):
                        y = ot[q]
                        if y < x and y >= x - L_CUT:
                            lam += A[i, oc[q]] * gdens(x - y, cpar[oc[q]], gpar[oc[q]])
                else:
                    for q in range(lat_n[s3]):
                        y = lat_t[s3, q]
                        if y < x and y >= x - L_CUT:
                            lam += A[i, lat_c[s3, q]] * gdens(x - y, cpar[lat_c[s3, q]], gpar[lat_c[s3, q]])
                s3 -= 1
            s3 = s + 1
            while s3 < nseg and seg_a[s3] < x:
                if seg_obs[s3]:
                    for q in range(optr[s3], optr[s3 + 1]):
                        y = ot[q]
                        if y < x and y >= x - L_CUT:
                            lam += A[i, oc[q]] * gdens(x - y, cpar[oc[q]], gpar[oc[q]])
                else:
                    for q in range(lat_n[s3]):
                        y = lat_t[s3, q]
                        if y < x and y >= x - L_CUT:
                            lam += A[i, lat_c[s3, q]] * gdens(x - y, cpar[lat_c[s3, q]], gpar[lat_c[s3, q]])
                s3 += 1
            old = 0.0
            for q in range(lat_n[s]):
                y = lat_t[s, q]
                if x - y <= L_CUT:
                    old += A[i, lat_c[s, q]] * gdens(x - y, cpar[lat_c[s, q]], gpar[lat_c[s, q]])
            new = 0.0
            for q in range(nn):
                y = nt[q]
                if x - y <= L_CUT:
                    new += A[i, nc[q]] * gdens(x - y, cpar[nc[q]], gpar[nc[q]])
            lam_old = lam + old
            la += np.log(max(lam_old - old + new, 1e-300)) - np.log(max(lam_old, 1e-300))
        dL = 0.0
        for q in range(nn):
            j = nc[q]; y = nt[q]
            dL += colsum[j] * (gcdf(min(T - y, L_CUT), cpar[j], gpar[j]) - gcdf(b - y, cpar[j], gpar[j]))
        for q in range(lat_n[s]):
            j = lat_c[s, q]; y = lat_t[s, q]
            dL -= colsum[j] * (gcdf(min(T - y, L_CUT), cpar[j], gpar[j]) - gcdf(b - y, cpar[j], gpar[j]))
        la -= dL
        if np.log(np.random.uniform(0.0, 1.0)) < la:
            accept[0] += 1.0
            # sort the new content
            idx = np.argsort(nt[:nn])
            for q in range(nn):
                lat_t[s, q] = nt[idx[q]]; lat_c[s, q] = nc[idx[q]]
            lat_n[s] = nn
        accept[1] += 1.0


def fit(data_dir, mode, sweeps=300, seed=0, x0=120.0):
    rng = np.random.default_rng(seed)
    nb_seed(seed + 1)
    ev = pd.read_csv(f"{data_dir}/calls.csv")
    win = pd.read_csv(f"{data_dir}/windows.csv")
    ws = win["start"].to_numpy(float); we = win["end"].to_numpy(float)
    ot = ev["time"].to_numpy(float); oc = ev["species"].to_numpy(np.int64)
    T = float(we[-1])
    nsteps = int(np.ceil(T / DT))
    sbin = (((np.arange(nsteps) + 0.5) * DT % DAY) / 3600.0).astype(np.int64) % K
    expo = np.zeros(nsteps)
    for a, b in zip(ws, we):
        a2 = a + (x0 if mode == "trim" else 0.0)
        for st in range(int(a2 // DT), int(np.ceil(b / DT))):
            expo[st] += max(0.0, min(b, (st + 1) * DT) - max(a2, st * DT))
    if mode == "ref":
        expo[:] = DT
    n_obs = np.bincount(oc, minlength=D).astype(float)
    # segments (ref)
    seg_a, seg_b, seg_obs = [], [], []
    prev = 0.0
    for a, b in zip(ws, we):
        if a > prev:
            seg_a.append(prev); seg_b.append(a); seg_obs.append(False)
        seg_a.append(a); seg_b.append(b); seg_obs.append(True); prev = b
    if prev < T:
        seg_a.append(prev); seg_b.append(T); seg_obs.append(False)
    seg_a = np.asarray(seg_a); seg_b = np.asarray(seg_b); seg_obs = np.asarray(seg_obs)
    sidx = np.searchsorted(seg_a, ot, side="right") - 1
    optr = np.zeros(len(seg_a) + 1, np.int64)
    np.add.at(optr, sidx + 1, 1); optr = np.cumsum(optr)
    ngap = len(seg_a)
    lat_t = np.zeros((ngap, CAP)); lat_c = np.zeros((ngap, CAP), np.int64); lat_n = np.zeros(ngap, np.int64)

    A = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    cov = expo.sum() / T
    phi = np.repeat((0.6 * n_obs / (T * (cov if mode != "ref" else 1.0) * (1.0 if mode != "ref" else 0.5)))[:, None], K, 1)
    if mode == "ref":
        phi = np.repeat((0.6 * n_obs / (expo_cov(ws, we, T) * T))[:, None], K, 1)
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    Lidx = np.full((D, nsteps), Q // 2, np.int64)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); nacc = 0
    acc = np.zeros(2)
    tt0 = time.time()
    for sw in range(sweeps):
        if mode == "ref":
            gap_sweep(seg_a, seg_b, seg_obs, optr, ot, oc, lat_t, lat_c, lat_n, Lq, Lidx, phi, A, cpar, gpar, T, acc)
            lt = np.concatenate([lat_t[g, :lat_n[g]] for g in range(ngap)]) if lat_n.sum() else np.zeros(0)
            lc = np.concatenate([lat_c[g, :lat_n[g]] for g in range(ngap)]) if lat_n.sum() else np.zeros(0, np.int64)
            t = np.r_[ot, lt]; c = np.r_[oc, lc].astype(np.int64); isobs = np.r_[np.ones(len(ot), bool), np.zeros(len(lt), bool)]
            o = np.argsort(t, kind="stable"); t, c, isobs = t[o], c[o], isobs[o]
            scored = np.ones(len(t), bool)
            lo_ptr = np.arange(len(t) + 1, dtype=np.int64); plo = np.zeros(len(t)); phi_ = np.minimum(L_CUT, T - t)
        else:
            if sw == 0:
                t, c = ot, oc; isobs = np.ones(len(t), bool)
                if mode == "trim":
                    k = np.searchsorted(ws, t, side="right") - 1
                    scored = (t - ws[k]) >= x0
                else:
                    scored = np.ones(len(t), bool)
                lo_ptr, plo, phi_ = exposure_pieces(t, ws, we, x0 if mode == "trim" else 0.0)
        if mode == "ref" or sw == 0:
            kptr, pl, lag = make_pairs(t)
            step = np.minimum((t // DT).astype(np.int64), nsteps - 1)
            binidx = ((t % DAY) / 3600.0).astype(np.int64) % K
            lab = np.zeros(len(t), np.int64); par = np.full(len(t), -1, np.int64); pchild = np.zeros(len(t))
        gibbs(c, step, binidx, scored, kptr, pl, lag, Lq, Lidx, phi, A, cpar, gpar, lab, par, rng.uniform(size=len(t)), pchild)
        pri = np.exp(-0.5 * (logL / sigma) ** 2); pri /= pri.sum()
        jumps, ss2, ndraw = ffbs(c, step, lab == 0, expo, phi, sbin, nsteps, Lq, pri, p,
                                 rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx)
        sigma = float(np.sqrt(ss2 / ndraw)); p = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lq[Lidx[i]] * expo)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ch = lab == 1
        pc = par[ch]; lagc = t[ch] - t[pc]
        Mj = np.zeros(D)
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() >= 5:
                res = minimize(kernel_obj_nb, np.log([cpar[j], gpar[j]]), args=(lagc[sel], t, lo_ptr, plo, phi_, c, j),
                               method="L-BFGS-B", bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],
                               options={"maxiter": 30})
                cpar[j], gpar[j] = np.exp(res.x)
            Mj[j] = piece_mass(t, lo_ptr, plo, phi_, cpar[j], gpar[j], np.zeros(1), c, j)
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc]), 1.0)
        A = cnt / np.maximum(Mj[None, :], 1e-12)
        if sw >= burn:
            accA += A
            ob = isobs
            accF += np.bincount(c[ob], weights=pchild[ob], minlength=D) / n_obs
            nacc += 1
        if sw % 50 == 0:
            print(sw, round(time.time() - tt0, 1), np.round(A, 3).tolist(), "acc", round(acc[0] / max(acc[1], 1), 3),
                  "nlat", int(lat_n.sum()), flush=True)
    A = accA / nacc; f = accF / nacc
    return dict(A=A.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=f.round(4).tolist(),
                c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(), sigma=round(sigma, 3), dwell=round(DT / p, 1),
                secs=round(time.time() - tt0, 1), acc=round(acc[0] / max(acc[1], 1), 3))


def expo_cov(ws, we, T):
    return float((we - ws).sum() / T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("mode")
    ap.add_argument("--x", type=float, default=120.0)
    ap.add_argument("--sweeps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    est = fit(a.dir, a.mode, a.sweeps, a.seed, a.x)
    tr = json.load(open(f"{a.dir}/truth.json"))
    At = np.asarray(tr["A"]); Ae = np.asarray(est["A"])
    err = dict(maxA=float(np.abs(Ae - At).max()), drho=est["rho"] - tr["rho"],
               maxf=float(np.max(np.abs(np.asarray(est["f"]) - np.asarray(tr["f"])))))
    print(json.dumps(dict(dir=a.dir, mode=a.mode, x=a.x, est=est, err=err)))
    with open("results.jsonl", "a") as fh:
        fh.write(json.dumps(dict(dir=a.dir, mode=a.mode, x=a.x, est=est, err=err, truth=tr)) + "\n")
