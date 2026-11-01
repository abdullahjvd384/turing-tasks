"""Reference estimator for #404460 (heritable burstiness), prototype.

Model (the stated one, with the unstated parts made flexible):
  * decisions: every trade of instrument j evokes Poisson(B[i, j]) decisions on instrument i, whose primary
    (first) trades follow at delays from the stated truncated power law g_j (c_j in [2, 20] s, gamma_j in
    [0.4, 0.9], support [0, 600] s); exogenous decisions: Cox process L_i(t) * phi_i(hour of day), phi a 24-bin
    daily profile, L_i a hidden activity level modelled as a Markov jump process on a 41-point log grid;
  * bursts: a decision is a burst with probability pi_a, where a is what started it: 0 exogenous, 1 evoked by a
    trade of a single-trade decision, 2 evoked by a trade of a burst decision; given a burst, the number n >= 1
    of later trades has an unrestricted law r_n (n = 1..15), their instruments a free matrix q (row = primary
    instrument) and their delays a histogram h on (0, 2] s; later trades never lead bursts;
  * cause inheritance: a later trade has the cause of its primary trade.

Fit: stochastic EM. Every trade's role (exogenous primary, later trade of an earlier primary within 2 s, evoked
primary of an earlier trade within 600 s) is updated by a Gibbs sweep in time order. The burst status of a
decision enters twice: through its own probability P(n | a) (1 - pi_a for n = 0, pi_a r_n otherwise) and through
the statuses of the decisions its trades evoked, prod pi_s^{#burst children} (1 - pi_s)^{#single children} with s
its own status. So when a trade becomes the first later trade of a single-trade primary l, l turns into a burst and
the weight carries the ratio of these products over l's evoked decisions (counts cH, cS kept per trade).
M-step: B, kernels (exact truncated likelihood with end-of-record censoring), pi_a, r, q, h, profile, level.

Reported: B (averaged over the second half of the sweeps); the reflexivity index = spectral radius of the 6 x 6
next-generation matrix over (instrument, burst status) built from B, pi_S, pi_H, E[n], q (averaged over sweeps);
the endogenous fraction (Rao-Blackwellised). Diagnostics: rho of the trade-weighted 3 x 3 trade-level matrix.

usage: python3 ref.py --data-dir DIR --output FILE.json [--sweeps N] [--seed S]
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
def ffbs(c, step, isbg, binidx, phi, sbin, nsteps, Lq, pri, p, u_init, u_jump, u_pick, Lidx):
    """Sample the level path of every instrument from the exogenous primary trades (Cox likelihood)."""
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
def dstat(l, lab, nfol):
    """Burst status of the decision of trade l (1 burst, 0 single)."""
    if lab[l] == 1 or nfol[l] > 0:
        return 1
    return 0


@njit(cache=False)
def gibbs(c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, B, cpar, gpar, piv, r, q, h, lab, par, nfol, cH, cS,
          u, pchild):
    """One sweep in time order. lab: 0 exogenous primary, 1 later trade (follower), 2 evoked primary.
    cH[x], cS[x]: number of evoked primaries whose parent is trade x that are bursts / single-trade decisions."""
    N = c.shape[0]; hw = W / HB
    lpH = np.log(piv[2] / piv[1]); lqH = np.log((1.0 - piv[2]) / (1.0 - piv[1]))
    wbuf = np.zeros(8192); kind = np.zeros(8192, np.int64); who = np.zeros(8192, np.int64)
    for k in range(N):
        # ---- remove trade k from its current role
        if lab[k] == 1:
            l = par[k]
            nfol[l] -= 1
            if nfol[l] == 0 and lab[l] == 2:
                cH[par[l]] -= 1; cS[par[l]] += 1
        elif lab[k] == 2:
            if nfol[k] > 0:
                cH[par[k]] -= 1
            else:
                cS[par[k]] -= 1
        primary_only = nfol[k] > 0          # a trade that leads later trades stays a primary trade
        tk = 1 if primary_only else 0       # its burst status as a primary trade
        i = c[k]
        # children factor of trade k: ratio F(burst) / F(single) over the decisions k evoked
        fH = np.exp(cH[k] * lpH + cS[k] * lqH)
        fk = fH if tk == 1 else 1.0          # factor for k as a primary trade (relative to F(single))
        own0 = piv[0] if tk == 1 else 1.0 - piv[0]
        wbuf[0] = Lq[Lidx[i, step[k]]] * phi[i, binidx[k]] * own0 * fk; kind[0] = 0; who[0] = -1
        tot = wbuf[0]; tch = 0.0
        m = 1
        for pp in range(kptr[k], kptr[k + 1]):
            if m >= 8190:
                break
            l = pl[pp]; j = c[l]
            a = 1 + dstat(l, lab, nfol)
            own = piv[a] if tk == 1 else 1.0 - piv[a]
            v = B[i, j] * gdens(lag[pp], cpar[j], gpar[j]) * own * fk
            wbuf[m] = v; kind[m] = 2; who[m] = l; tot += v; tch += v; m += 1
            if (not primary_only) and lag[pp] <= W and lag[pp] > 0.0 and lab[l] != 1 and nfol[l] < NMAX:
                b = min(int(lag[pp] / hw), HB - 1)
                nl = nfol[l]
                if nl == 0:
                    al = 0 if lab[l] == 0 else 1 + dstat(par[l], lab, nfol)
                    ratio = piv[al] / (1.0 - piv[al]) * r[1] * np.exp(cH[l] * lpH + cS[l] * lqH)
                else:
                    ratio = (nl + 1) * r[nl + 1] / max(r[nl], 1e-300)
                v = ratio * q[j, i] * h[b] / hw * fH
                wbuf[m] = v; kind[m] = 1; who[m] = l; tot += v
                if lab[l] == 2:
                    tch += v
                m += 1
        pchild[k] = tch / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for rr in range(m):
            acc += wbuf[rr]
            if x <= acc:
                s = rr; break
        lab[k] = kind[s]; par[k] = who[s]
        if kind[s] == 2:
            if tk == 1:
                cH[who[s]] += 1
            else:
                cS[who[s]] += 1
        elif kind[s] == 1:
            l = who[s]
            nfol[l] += 1
            if nfol[l] == 1 and lab[l] == 2:
                cS[par[l]] -= 1; cH[par[l]] += 1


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


def next_generation(B, piS, piH, En, q):
    """6 x 6 mean matrix over (status, instrument): index status * 3 + instrument, status 1 = burst."""
    C = np.eye(D) + En * q.T
    Km = np.zeros((2 * D, 2 * D))
    for b, pb in ((0, piS), (1, piH)):
        Km[D:, b * D:(b + 1) * D] = pb * (C @ B)
        Km[:D, b * D:(b + 1) * D] = (1.0 - pb) * B
    return Km


def trade_branching(c, lab, par, cnt_primary, M):
    """Trade-weighted trade-level matrix (#393492's target), diagnostic only."""
    cnt = cnt_primary.copy()
    fo = np.flatnonzero(lab == 1)
    lead = par[fo]
    ev = lab[lead] == 2
    np.add.at(cnt, (c[fo[ev]], c[par[lead[ev]]]), 1.0)
    return cnt / np.maximum(M[None, :], 1e-12)


def fit(data_dir, sweeps=400, seed=0, burn=None, heritable=True):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/trades.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    N = len(t)
    T = t1 - t0
    nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    kptr, pl, lag = make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    B = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    piv = np.array([0.2, 0.2, 0.2]); r = np.r_[0.0, np.full(NMAX, 1.0 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.4 * n / T)[:, None], K, 1)
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    cH = np.zeros(N, np.int64); cS = np.zeros(N, np.int64)
    Lidx = np.zeros((D, nsteps), np.int64)
    pchild = np.zeros(N)
    burn = sweeps // 2 if burn is None else burn
    accB = np.zeros((D, D)); accF = np.zeros(D); accRho = 0.0; accRhoA = 0.0; accPi = np.zeros(3); nacc = 0
    hw = W / HB
    for sw in range(sweeps):
        pri = np.exp(-0.5 * (logL / sigma) ** 2); pri /= pri.sum()
        jumps, ss2, ndraw = ffbs(c, step, lab == 0, binidx, phi, sbin, nsteps, Lq, pri, p,
                                 rng.uniform(size=D), rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx)
        gibbs(c, step, binidx, kptr, pl, lag, Lq, Lidx, phi, B, cpar, gpar, piv, r, q, h, lab, par, nfol, cH, cS,
              rng.uniform(size=N), pchild)
        # ---- M-step
        sigma = float(np.sqrt(ss2 / ndraw)); p = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lq[Lidx[i]] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() < 5:
                continue
            res = minimize(kernel_obj, np.log([cpar[j], gpar[j]]), args=(lagc[sel], cb[c == j]), method="L-BFGS-B",
                           bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))], options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        M = masses(c, cb, cpar, gpar)
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc]), 1.0)
        B = cnt / np.maximum(M[None, :], 1e-12)
        prim = np.flatnonzero(lab != 1)
        status = nfol[prim] > 0
        a = np.zeros(len(prim), np.int64)
        ev_ = lab[prim] == 2
        pp = par[prim[ev_]]
        a[ev_] = 1 + ((lab[pp] == 1) | (nfol[pp] > 0)).astype(np.int64)
        if heritable:
            for g in range(3):
                sel = a == g
                piv[g] = (status[sel].sum() + 0.5) / (sel.sum() + 1.0)
        else:
            piv[:] = (status.sum() + 0.5) / (len(prim) + 1.0)
        piv = np.clip(piv, 1e-4, 1 - 1e-4)
        hist = np.bincount(nfol[prim[status]], minlength=NMAX + 1)[:NMAX + 1].astype(float)
        hist[1:] += 0.5; hist[0] = 0.0
        r = hist / hist.sum()
        fo = lab == 1; pf = par[fo]
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        if sw >= burn:
            En = float((np.arange(NMAX + 1) * r).sum())
            Km = next_generation(B, piv[1], piv[2], En, q)
            accRho += float(np.max(np.abs(np.linalg.eigvals(Km))))
            accRhoA += float(np.max(np.abs(np.linalg.eigvals(trade_branching(c, lab, par, cnt, M)))))
            accB += B; accPi += piv
            accF += np.bincount(c, weights=pchild, minlength=D) / n; nacc += 1
    Bm = accB / nacc; f = accF / nacc
    return dict(B=Bm.round(5).tolist(), rho=accRho / nacc, f=f.round(5).tolist(), rho_trade_weighted=accRhoA / nacc,
                pi=(accPi / nacc).round(4).tolist(), c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(),
                r=r.round(3).tolist(), q=q.round(3).tolist(), sigma=round(sigma, 3), dwell=round(DT / p, 1),
                follower_share=float((lab == 1).mean()))


def estimate(data_dir, **kw):
    est = fit(data_dir, **kw)
    B = np.asarray(est["B"]); B = np.where(B < 1e-4, 0.0, B)
    f = np.clip(np.asarray(est["f"]), 0.0, 1.0)
    out = {"decision_matrix": [[float(x) for x in row] for row in B.round(6)],
           "reflexivity_index": float(round(est["rho"], 6)),
           "endogenous_fraction": [float(x) for x in f.round(6)]}
    return out, est


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--sweeps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shared", action="store_true", help="control: one burst probability (no heritability)")
    ap.add_argument("--diag", default=None)
    args = ap.parse_args()
    out, est = estimate(args.data_dir, sweeps=args.sweeps, seed=args.seed, heritable=not args.shared)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)
    if args.diag:
        with open(args.diag, "w") as fh:
            json.dump(est, fh, indent=1)
