"""Reference estimator for post-alarm-silence.

Model (the stated one, with the unstated parts made flexible):
  * vocal responses: a call of species j at t_l evokes species-i calls with intensity Phi(t) A[i, j] g_j(t - t_l),
    g_j the stated truncated power law (c_j in [2, 20] s, gamma_j in [0.4, 0.9], support [0, 600] s);
  * exogenous calls: L_i(t) * prof_i(hour of day) * Phi(t), prof a 24-bin daily profile, L_i a hidden activity
    level modelled as a Markov jump process on a 41-point log grid (keep with probability 1 - p per 60-s step,
    otherwise redraw from a log-normal prior; p and the log-sd are estimated);
  * alarm (co-evoked) calls: each exogenous call leads a cluster of n >= 0 followers at delays in (0, 2] s; the
    count law p_n (n = 0..10), the follower-species matrix q and the delay histogram h (8 bins) are free;
  * post-alarm silence: Phi(t) = product of psi(t - t_d) over the disturbances d (leaders with >= 1 follower)
    with 0 < t - t_d < 600 s; psi is a free non-decreasing step function on 17 bins of [0, 600) s (at most 1).
    Followers are not silenced.

Fit: stochastic EM. The latent label of every call (exogenous leader, follower of an earlier leader within 2 s,
or response to an earlier call within 600 s) is updated by a Gibbs sweep in time order. Adding a follower to a
leader with n followers multiplies the likelihood by (n + 1) p_{n+1} / p_n * q * h (Janossy densities); when
the leader had no follower, it also becomes a disturbance, which multiplies the likelihood by the silence it
imposes on the next 600 s: the product of psi over the non-follower calls there times
exp(-integral of the intensity times (psi - 1)) (intensity on a 2-s grid). The exogenous and response options
carry Phi at the call. The level paths are sampled by forward filtering / backward sampling from the exogenous
calls with the silenced exposure. M-step every sweep: A and (c_j, gamma_j) by the exact likelihood given the
labels, whose exposure is sum_l integral Phi(t_l + s) g_j(s) ds (Phi taken at the midpoints of 25 lag bins);
p_n, q, h, the profile, the level parameters; psi by one multiplicative score step per bin followed by isotonic
(non-decreasing) regression. 300 sweeps with a fixed seed, the second half averaged; the response fraction is
the average response-label probability (Rao-Blackwellised).

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

D = 3
L_CUT = 600.0
U = 600.0
DAY = 86400.0
DT = 60.0
GDT = 2.0
K = 24
Q = 41
LOG_RANGE = 3.0
W = 2.0
HB = 8
NMAX = 10
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
SWEEPS = 300
SE = np.array([0., 5., 10., 20., 30., 45., 60., 90., 120., 150., 180., 240., 300., 360., 420., 480., 540., 600.])
NSB = len(SE) - 1
LE = np.array([0., .25, .5, 1., 1.5, 2., 3., 4., 5., 7., 10., 15., 20., 30., 45., 60., 90., 120., 180., 240.,
               300., 360., 420., 480., 540., 600.])
NLB = len(LE) - 1


@njit(cache=False)
def sbin(u, se):
    lo = 0; hi = se.shape[0] - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if u >= se[mid]:
            lo = mid
        else:
            hi = mid
    return lo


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
def gdens(s, cc, gg):
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (gg / cc) * (1.0 + s / cc) ** (-(1.0 + gg)) / z


@njit(cache=False)
def gcdf(s, cc, gg):
    if s >= L_CUT:
        return 1.0
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (1.0 - (1.0 + s / cc) ** (-gg)) / z


@njit(cache=False)
def toggle(l, sgn, t, logpsi, se, logPhiC, logPhiG, NG):
    """Add (sgn=+1) or remove (-1) disturbance l's silence on calls and grid."""
    tl = t[l]; N = t.shape[0]
    m = l + 1
    while m < N and t[m] - tl < U:
        u = t[m] - tl
        if u > 0.0:
            logPhiC[m] += sgn * logpsi[sbin(u, se)]
        m += 1
    g0 = int(tl / GDT - 0.5) + 1
    if g0 < 0:
        g0 = 0
    g = g0
    while g < NG:
        u = (g + 0.5) * GDT - tl
        if u >= U:
            break
        if u > 0.0:
            logPhiG[g] += sgn * logpsi[sbin(u, se)]
        g += 1


@njit(cache=False)
def dfac(l, k, t, lab, logpsi, se, lamG, logPhiG, NG):
    """log likelihood change when exogenous call l (no followers) becomes a disturbance, call k excluded."""
    tl = t[l]; N = t.shape[0]
    lp = 0.0
    m = l + 1
    while m < N and t[m] - tl < U:
        u = t[m] - tl
        if u > 0.0 and m != k and lab[m] != 1:
            lp += logpsi[sbin(u, se)]
        m += 1
    comp = 0.0
    g = int(tl / GDT - 0.5) + 1
    if g < 0:
        g = 0
    while g < NG:
        u = (g + 0.5) * GDT - tl
        if u >= U:
            break
        if u > 0.0:
            comp += lamG[g] * np.exp(logPhiG[g]) * (np.exp(logpsi[sbin(u, se)]) - 1.0)
        g += 1
    return lp - comp * GDT


@njit(cache=False)
def resp_grid(t, c, asum, cpar, gpar, NG):
    """Response intensity (summed over responding species, before silence) on the grid; the kernel is
    averaged over each 2-s cell (expected value for a call placed uniformly in its cell)."""
    nk = int(L_CUT / GDT) + 1
    tab = np.zeros((D, nk + 1))
    for j in range(D):
        prev = 0.0
        for kk in range(nk + 1):
            hi = gcdf(min((kk + 0.5) * GDT, L_CUT), cpar[j], gpar[j])
            tab[j, kk] = asum[j] * (hi - prev) / GDT
            prev = hi
    out = np.zeros(NG)
    for m in range(t.shape[0]):
        j = c[m]
        g0 = int(t[m] / GDT)
        for kk in range(nk + 1):
            g = g0 + kk
            if g >= NG:
                break
            out[g] += tab[j, kk]
    return out


@njit(cache=False)
def ffbs(c, step, isbg, phi, sb60, nsteps, expo, Lq, pri, p, u_jump, u_pick, Lidx):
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
            Ph = phi[i, sb60[t]] * expo[t]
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
def gibbs(t, c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol, u,
          pchild, logpsi, se, logPhiC, logPhiG, lamG, NG):
    N = c.shape[0]; hw = W / HB
    R = np.zeros(NMAX + 1)
    for n in range(NMAX):
        R[n] = (n + 1) * pcount[n + 1] / max(pcount[n], 1e-300)
    wbuf = np.zeros(4096); kind = np.zeros(4096, np.int64); who = np.zeros(4096, np.int64)
    for k in range(N):
        if lab[k] == 0 and nfol[k] > 0:
            pchild[k] = 0.0
            continue
        if lab[k] == 1:
            l0 = par[k]
            nfol[l0] -= 1
            if nfol[l0] == 0:
                toggle(l0, -1.0, t, logpsi, se, logPhiC, logPhiG, NG)
        i = c[k]
        Pk = np.exp(logPhiC[k])
        wbuf[0] = Lq[Lidx[i, step[k]]] * phi[i, binidx[k]] * pcount[0] * Pk; kind[0] = 0; who[0] = -1
        tot = wbuf[0]; tch = 0.0
        m = 1
        for pp in range(kptr[k], kptr[k + 1]):
            if m >= 4094:
                break
            l = pl[pp]; j = c[l]
            v = A[i, j] * gdens(lag[pp], cpar[j], gpar[j]) * Pk
            wbuf[m] = v; kind[m] = 2; who[m] = l; tot += v; tch += v; m += 1
            if lag[pp] <= W and lag[pp] > 0.0 and lab[l] == 0 and nfol[l] < NMAX:
                b = min(int(lag[pp] / hw), HB - 1)
                v = R[nfol[l]] * q[j, i] * h[b] / hw
                if nfol[l] == 0:
                    v *= np.exp(min(dfac(l, k, t, lab, logpsi, se, lamG, logPhiG, NG), 50.0))
                wbuf[m] = v; kind[m] = 1; who[m] = l; tot += v; m += 1
        pchild[k] = tch / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += wbuf[r]
            if x <= acc:
                s = r; break
        lab[k] = kind[s]; par[k] = who[s]
        if kind[s] == 1:
            l1 = who[s]
            nfol[l1] += 1
            if nfol[l1] == 1:
                toggle(l1, 1.0, t, logpsi, se, logPhiC, logPhiG, NG)


@njit(cache=False)
def rebuild_phi(t, isdist, logpsi, se, NG):
    N = t.shape[0]
    logPhiC = np.zeros(N); logPhiG = np.zeros(NG)
    for l in range(N):
        if isdist[l]:
            toggle(l, 1.0, t, logpsi, se, logPhiC, logPhiG, NG)
    return logPhiC, logPhiG


@njit(cache=False)
def psi_stats(t, lab, isdist, lamG, logPhiG, se, NG):
    """Numerator (non-co-evoked calls) and exposure per silence bin."""
    N = t.shape[0]; nb = se.shape[0] - 1
    num = np.zeros(nb); den = np.zeros(nb)
    for l in range(N):
        if not isdist[l]:
            continue
        tl = t[l]
        m = l + 1
        while m < N and t[m] - tl < U:
            u = t[m] - tl
            if u > 0.0 and lab[m] != 1:
                num[sbin(u, se)] += 1.0
            m += 1
        g = int(tl / GDT - 0.5) + 1
        if g < 0:
            g = 0
        while g < NG:
            u = (g + 0.5) * GDT - tl
            if u >= U:
                break
            if u > 0.0:
                den[sbin(u, se)] += lamG[g] * np.exp(logPhiG[g]) * GDT
            g += 1
    return num, den


@njit(cache=False)
def lag_exposure(t, c, T, logpsi, se, isdist, le):
    """W[j, b]: sum over calls l of species j of Phi(t_l + mid of lag bin b) (0 beyond the record end)."""
    N = t.shape[0]; nb = le.shape[0] - 1
    Wm = np.zeros((D, nb))
    dts = np.empty(N); nd = 0
    for l in range(N):
        if isdist[l]:
            dts[nd] = t[l]; nd += 1
    lo = 0
    for l in range(N):
        tl = t[l]
        while lo < nd and dts[lo] < tl - U:
            lo += 1
        for b in range(nb):
            s = 0.5 * (le[b] + le[b + 1]); x = tl + s
            if x >= T:
                break
            lp = 0.0
            d = lo
            while d < nd and dts[d] < x:
                u = x - dts[d]
                if u > 0.0 and u < U:
                    lp += logpsi[sbin(u, se)]
                d += 1
            Wm[c[l], b] += np.exp(lp)
    return Wm


def pava_nondec(y, w):
    y = list(y); w = list(w); blocks = []
    for yi, wi in zip(y, w):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            y2, w2, n2 = blocks.pop(); y1, w1, n1 = blocks.pop()
            ww = w1 + w2
            blocks.append([(y1 * w1 + y2 * w2) / max(ww, 1e-300), ww, n1 + n2])
    out = []
    for yb, wb, nb in blocks:
        out += [yb] * nb
    return np.array(out)


def kernel_obj(x, lags_j, Wj):
    cc, gg = np.exp(x)
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    v = np.sum(np.log(np.maximum((gg / cc) * (1.0 + lags_j / cc) ** (-(1.0 + gg)) / z, 1e-300)))
    G = (1.0 - (1.0 + LE / cc) ** (-gg)) / z
    M = float(np.sum(Wj * np.diff(G)))
    return -(v - len(lags_j) * np.log(max(M, 1e-300)))


def fit(data_dir, sweeps=None, seed=0, init="clusters"):
    sweeps = SWEEPS if sweeps is None else sweeps
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/calls.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["species"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    N = len(t); T = t1 - t0
    nsteps = int(T / DT); per = int(round(DT / GDT)); NG = nsteps * per
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % DAY) / 3600.0).astype(np.int64) % K
    sb60 = ((((np.arange(nsteps) + 0.5) * DT + t0) % DAY) / 3600.0).astype(np.int64) % K
    gstep = np.arange(NG) // per
    gbin = sb60[gstep]
    kptr, pl, lag = make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.6 * n / T)[:, None], K, 1)
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    Lidx = np.zeros((D, nsteps), np.int64)
    pchild = np.zeros(N)
    logpsi = np.full(NSB, np.log(0.7))
    if init == "clusters":
        # start with the fast groups formed: a call with no call in the 2 s before it leads every call
        # within 2 s after it (at most NMAX); the sampler then removes the false followers
        for k in range(N):
            if lab[k] == 1 or (k > 0 and t[k] - t[k - 1] <= W):
                continue
            m = k + 1
            while m < N and t[m] - t[k] <= W and nfol[k] < NMAX:
                if t[m] > t[k]:
                    lab[m] = 1; par[m] = k; nfol[k] += 1
                m += 1
    logPhiC, logPhiG = rebuild_phi(t, (lab == 0) & (nfol > 0), logpsi, SE, NG)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); accP = np.zeros(NSB); nacc = 0
    hw = W / HB
    for sw in range(sweeps):
        expo = np.exp(logPhiG).reshape(nsteps, per).sum(1) * GDT      # silenced exposure per level step
        pri = np.exp(-0.5 * (logL / sigma) ** 2); pri /= pri.sum()
        jumps, ss2, ndraw = ffbs(c, step, lab == 0, phi, sb60, nsteps, expo, Lq, pri, p,
                                 rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx)
        lamG = resp_grid(t, c, A.sum(0), cpar, gpar, NG)
        for i in range(D):
            lamG += Lq[Lidx[i, gstep]] * phi[i, gbin]
        gibbs(t, c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol,
              rng.uniform(size=N), pchild, logpsi, SE, logPhiC, logPhiG, lamG, NG)
        # ---- M-step
        sigma = float(np.sqrt(ss2 / ndraw)); p = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
        bg = lab == 0
        isdist = bg & (nfol > 0)
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sb60, Lq[Lidx[i]] * expo)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        Wm = lag_exposure(t, c, T, logpsi, SE, isdist, LE)
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() < 5:
                continue
            res = minimize(kernel_obj, np.log([cpar[j], gpar[j]]), args=(lagc[sel], Wm[j]), method="L-BFGS-B",
                           bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],
                           options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        M = np.array([np.sum(Wm[j] * np.diff((1.0 - (1.0 + LE / cpar[j]) ** (-gpar[j])) /
                                           (1.0 - (1.0 + L_CUT / cpar[j]) ** (-gpar[j])))) for j in range(D)])
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc]), 1.0)
        A = cnt / np.maximum(M[None, :], 1e-12)
        fo = lab == 1; pf = par[fo]
        hist = np.bincount(nfol[bg], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pcount = hist / hist.sum()
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        # silence: one multiplicative score step per bin, then the non-decreasing projection (at most 1)
        lamG = resp_grid(t, c, A.sum(0), cpar, gpar, NG)
        for i in range(D):
            lamG += Lq[Lidx[i, gstep]] * phi[i, gbin]
        nb_, eb_ = psi_stats(t, lab, isdist, lamG, logPhiG, SE, NG)
        ps = np.exp(logpsi)
        newp = np.where(eb_ > 0, ps * (nb_ + 0.5) / (eb_ + 0.5), ps)
        newp = np.minimum(pava_nondec(np.minimum(newp, 1.0), eb_ / np.maximum(ps, 1e-9) + 1e-9), 1.0)
        logpsi = np.log(np.maximum(newp, 1e-3))
        logPhiC, logPhiG = rebuild_phi(t, isdist, logpsi, SE, NG)
        if sw >= burn:
            accA += A; accF += np.bincount(c, weights=pchild, minlength=D) / n; accP += np.exp(logpsi); nacc += 1
    A = accA / nacc; f = accF / nacc
    return dict(A=A.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=f.round(4).tolist(),
                c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(), pcount=pcount.round(3).tolist(),
                psi=(accP / nacc).round(3).tolist(), ndist=int(isdist.sum()), sigma=round(sigma, 3),
                dwell=round(DT / p, 1), fol_share=float((lab == 1).mean()))


def estimate(data_dir):
    est = fit(data_dir)
    A = np.where(np.asarray(est["A"]) < 1e-4, 0.0, np.asarray(est["A"]))
    f = np.clip(np.asarray(est["f"]), 0.0, 1.0)
    return {"response_matrix": [[float(x) for x in row] for row in A.round(6)],
            "response_fraction": [float(x) for x in f.round(6)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)
