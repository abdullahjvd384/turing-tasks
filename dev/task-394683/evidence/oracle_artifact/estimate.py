"""Reference estimator for split-order-reflexivity.

Model (the stated one, with the unstated parts made flexible):
  * plans: every decision belongs to a plan, a sequence of decisions on one instrument; each further decision's
    primary trade follows the previous decision's primary trade by a gap in [30, 300] s. The plan-length law
    enters through a continuation probability r[p] per position p of a decision in its plan (p = 1..11, shrunk
    towards the pooled rate), the gap law through a free 27-bin histogram on [30, 300] s; a decision has at most
    one continuation;
  * evocation: every trade of instrument j evokes Poisson(B[i, j]) plans on instrument i, whose first primary
    trades follow at delays from the stated truncated power law g (one density for every pair of instruments,
    c in [2, 20] s, gamma in [0.4, 0.9], support [0, 600] s); exogenous plans: Cox process L_i(t) * phi_i(hour of day), phi a 24-bin daily profile,
    L_i a hidden activity level modelled as a Markov jump process on a 41-point log grid (keep with probability
    1 - p per 60-s step, otherwise redraw from a log-normal prior; p and the log-sd are estimated);
  * bursts: every primary trade is followed by n >= 0 later trades of its decision ("followers") at delays in
    (0, 2] s; the count law p_n (n = 0..15), the follower-instrument matrix q and the delay histogram h (8 bins)
    are unrestricted and estimated; followers do not lead bursts;
  * cause inheritance: every trade of a plan has the cause of the plan's first decision, so the continuation
    decisions of an evoked plan and all their followers are endogenous trades evoked by the plan's parent.

Fit: stochastic EM. The latent label of every trade (exogenous plan start, follower of an earlier primary trade
within 2 s, evoked plan start from an earlier trade within 600 s, or continuation of an earlier same-instrument
primary trade 30-300 s before that has no continuation yet) is updated by a Gibbs sweep in time order. A
continuation option carries r[p] f(gap) / (1 - r[p] F(time left)) for the earlier decision at position p and the
plan factors of the trade's own downstream chain at its new positions; adding a follower multiplies the
likelihood by (n + 1) p_{n+1} / p_n * q * h (Janossy densities of the burst), a new primary trade by p_0. The
level paths are sampled by forward filtering / backward sampling from the exogenous plan starts. Every sweep ends
with the M-step (B and the kernel parameters by the exact truncated likelihood with the end-of-record
censoring, r, the gap histogram, p_n, q, h, the profile, the level parameters). The reported branching matrix
counts, for every parent trade, every trade of the plans it evoked: A[i, j] = (# instrument-i endogenous trades
whose plan's parent is of instrument j) / (exposure of the instrument-j parents). Estimates are averaged over the
second half of the sweeps.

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
DAY = 86400.0
DT = 60.0
K = 24
Q = 41
LOG_RANGE = 3.0
W = 2.0
HB = 8
NMAX = 15
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
GAP_LO, GAP_HI = 30.0, 300.0
GB = 27
GW = (GAP_HI - GAP_LO) / GB
KMAX = 12
EPS = 0.0015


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
def gapbin(s):
    b = int((s - GAP_LO) / GW)
    if b < 0:
        b = 0
    if b > GB - 1:
        b = GB - 1
    return b


@njit(cache=False)
def gapcdf(s, fg):
    if s <= GAP_LO:
        return 0.0
    if s >= GAP_HI:
        return 1.0
    x = (s - GAP_LO) / GW
    b = int(x)
    acc = 0.0
    for q in range(b):
        acc += fg[q]
    return acc + (x - b) * fg[b]


@njit(cache=False)
def ffbs(c, step, isbg, phi, sbin, nsteps, Lq, pri, p, u_jump, u_pick, Lidx):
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
            Ph = phi[i, sbin[t]] * DT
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
def chain_factor(k, p0, t, cens, child, r, fg):
    """Product of the plan factors of k's downstream chain when k sits at position p0."""
    v = 1.0; m = k; p = p0
    while True:
        if p >= KMAX:
            rp = 0.0
        else:
            rp = r[p]
        ch = child[m]
        if ch >= 0:
            v *= rp * fg[gapbin(t[ch] - t[m])] / GW
            if v == 0.0:
                return 0.0
            m = ch; p += 1
        else:
            v *= 1.0 - rp * gapcdf(cens[m], fg)
            return v


@njit(cache=False)
def gibbs(c, t, cens, step, binidx, kptr, pl, lag, Lq, Lidx, phi, B, cpar, gpar, pcount, q, h, r, fg, plans_on,
          lab, par, nfol, child, pos, u):
    N = c.shape[0]; hw = W / HB
    R = np.zeros(NMAX + 1)
    for n in range(NMAX):
        R[n] = (n + 1) * pcount[n + 1] / max(pcount[n], 1e-300)
    wbuf = np.zeros(16384); kind = np.zeros(16384, np.int64); who = np.zeros(16384, np.int64)
    for k in range(N):
        primary_only = nfol[k] > 0 or child[k] >= 0
        if lab[k] == 1:
            nfol[par[k]] -= 1
        elif lab[k] == 3:
            child[par[k]] = -1
        i = c[k]
        d1 = chain_factor(k, 1, t, cens, child, r, fg)          # plan factors of k's own chain as a plan start
        wbuf[0] = Lq[Lidx[i, step[k]]] * phi[i, binidx[k]] * pcount[0] * d1; kind[0] = 0; who[0] = -1
        tot = wbuf[0]
        m = 1
        for pp in range(kptr[k], kptr[k + 1]):
            if m >= 16380:
                break
            l = pl[pp]; j = c[l]
            v = B[i, j] * gdens(lag[pp], cpar[j], gpar[j]) * pcount[0] * d1
            wbuf[m] = v; kind[m] = 2; who[m] = l; tot += v; m += 1
            if (not primary_only) and lag[pp] <= W and lag[pp] > 0.0 and lab[l] != 1 and nfol[l] < NMAX:
                b = min(int(lag[pp] / hw), HB - 1)
                v = R[nfol[l]] * q[j, i] * h[b] / hw
                wbuf[m] = v; kind[m] = 1; who[m] = l; tot += v; m += 1
            if j == i and lab[l] != 1 and child[l] < 0 and lag[pp] >= GAP_LO - EPS and lag[pp] <= GAP_HI + EPS:
                pl_ = pos[l]
                if pl_ < KMAX:
                    den = 1.0 - r[pl_] * gapcdf(cens[l], fg)
                    v = r[pl_] * fg[gapbin(lag[pp])] / GW / max(den, 1e-12) * pcount[0] * chain_factor(k, pl_ + 1, t, cens, child, r, fg)
                    if v > 0.0:
                        wbuf[m] = v; kind[m] = 3; who[m] = l; tot += v; m += 1
        x = u[k] * tot; acc = 0.0; s = m - 1
        for rr in range(m):
            acc += wbuf[rr]
            if x <= acc:
                s = rr; break
        lab[k] = kind[s]; par[k] = who[s]
        if kind[s] == 1:
            nfol[who[s]] += 1
        elif kind[s] == 3:
            child[who[s]] = k
        # positions of k's chain
        newp = pos[who[s]] + 1 if kind[s] == 3 else 1
        mm = k
        while mm >= 0:
            pos[mm] = newp; newp += 1; mm = child[mm]


@njit(cache=False)
def kernel_obj(x, lags_j, cb_j):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for s in lags_j:
        v += np.log(max(gdens(s, cc, gg), 1e-300))
    M = 0.0
    for b in cb_j:
        M += gcdf(b, cc, gg)
    return -(v - lags_j.shape[0] * np.log(M))


@njit(cache=False)
def masses(c, cb, cpar, gpar):
    M = np.zeros(D)
    for l in range(c.shape[0]):
        M[c[l]] += gcdf(cb[l], cpar[c[l]], gpar[c[l]])
    return M


@njit(cache=False)
def roots(lab, par):
    """For every trade: the plan start of its decision's plan (follower -> its primary -> chain to the start)."""
    N = lab.shape[0]
    out = np.empty(N, np.int64)
    for k in range(N):
        m = par[k] if lab[k] == 1 else k
        while lab[m] == 3:
            m = par[m]
        out[k] = m
    return out


def fit(data_dir, sweeps=400, seed=0):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/trades.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    N = len(t); T = t1 - t0
    nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    kptr, pl, lag = make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    B = np.full((D, D), 0.05); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    r = np.zeros(KMAX + 1); r[1:KMAX] = 0.3
    fg = np.full(GB, 1.0 / GB)
    phi = np.repeat((0.3 * n / T)[:, None], K, 1)
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    child = np.full(N, -1, np.int64); pos = np.ones(N, np.int64)
    Lidx = np.zeros((D, nsteps), np.int64)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); nacc = 0
    hw = W / HB
    for sw in range(sweeps):
        pri = np.exp(-0.5 * (logL / sigma) ** 2); pri /= pri.sum()
        jumps, ss2, ndraw = ffbs(c, step, lab == 0, phi, sbin, nsteps, Lq, pri, p,
                                 rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx)
        gibbs(c, t, cb, step, binidx, kptr, pl, lag, Lq, Lidx, phi, B, cpar, gpar, pcount, q, h, r, fg, True,
              lab, par, nfol, child, pos, rng.uniform(size=N))
        sigma = float(np.sqrt(ss2 / ndraw)); p = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lq[Lidx[i]] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        if len(lagc) >= 5:            # one delay density for every pair of instruments: all evoked lags pooled
            res = minimize(kernel_obj, np.log([cpar[0], gpar[0]]), args=(lagc, cb), method="L-BFGS-B",
                           bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))], options={"maxiter": 30})
            cpar[:], gpar[:] = np.exp(res.x)
        M = masses(c, cb, cpar, gpar)
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc]), 1.0)
        B = cnt / np.maximum(M[None, :], 1e-12)
        prim = lab != 1
        fo = lab == 1; pf = par[fo]
        hist = np.bincount(nfol[prim], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pcount = hist / hist.sum()
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        # plans: free gap histogram and the continuation probability per position
        ct = lab == 3
        gaps = t[ct] - t[par[ct]]
        fgc = np.bincount(np.clip(((gaps - GAP_LO) / GW).astype(int), 0, GB - 1), minlength=GB).astype(float) + 0.2
        fg = fgc / fgc.sum()
        hasch = prim & (child >= 0)
        Fc = np.array([gapcdf(x, fg) for x in cb[prim & (child < 0)]])
        pp_ = pos[prim & (child < 0)]
        # continuation probability per position: censored Bernoulli counts, shrunk towards the pooled rate
        # (5 pseudo-trials) so that no position can lock at 0
        a_all = float(hasch.sum()); e_all = float(Fc.sum())
        rbar = a_all / max(a_all + e_all, 1e-12)
        for pz in range(1, KMAX):
            a = float((pos[hasch] == pz).sum()); e = float(Fc[pp_ == pz].sum())
            r[pz] = min((a + 5.0 * rbar) / (a + e + 5.0), 0.98)
        if sw >= burn:
            rt = roots(lab, par)
            endo = lab[rt] == 2
            parent = np.where(endo, par[rt], -1)
            cntA = np.zeros((D, D)); np.add.at(cntA, (c[endo], c[parent[endo]]), 1.0)
            accA += cntA / np.maximum(M[None, :], 1e-12)
            accF += np.bincount(c, weights=endo.astype(float), minlength=D) / n; nacc += 1
    A = accA / nacc; f = accF / nacc
    return dict(A=A.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=f.round(4).tolist(),
                B=B.round(4).tolist(), c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(), r=r.round(3).tolist(),
                fg=fg.round(3).tolist(), pcount=pcount.round(3).tolist(), sigma=round(sigma, 3), dwell=round(DT / p, 1))


def estimate(data_dir):
    est = fit(data_dir)
    A = np.where(np.asarray(est["A"]) < 1e-4, 0.0, np.asarray(est["A"]))
    f = np.clip(np.asarray(est["f"]), 0.0, 1.0)
    return {"branching_matrix": [[float(x) for x in row] for row in A.round(6)],
            "endogenous_fraction": [float(x) for x in f.round(6)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)
