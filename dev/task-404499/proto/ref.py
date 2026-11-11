"""Bench reference for #404499 (patient-order-reflexivity): stochastic EM over the latent role of every trade.

Roles: 0 X impatient exogenous primary; 1 T patient exogenous primary whose patience ran out; 2 R patient exogenous
primary released by an earlier trade of its instrument (the trigger); 3 E evoked primary (parent = an earlier trade
within 600 s); 4 F later trade (leg) of an earlier primary within 2 s.

Given the level path L and the parameters, the intensity of primaries on instrument i at time t is
    (1 - q_i) L0_i(t)                                   impatient exogenous decisions
  + q_i int_{t_last}^{t} L0_i(u) f_i(t - u) du          patient decisions whose patience runs out at t
  + sum_{trades l on i} Pi_l r_i(t - t_l)               patient decisions released by trade l
  + sum_{trades l} B[i, c_l] g_{c_l}(t - t_l)           evoked decisions
with L0_i = L_i * phi_i(hour), t_last the last trade on i before t, f_i / S_i the patience density / survival, and
Pi_l = q_i int_{t_prev(l)}^{t_l} L0_i(u) S_i(t_l - u) du the pool of patient decisions waiting when trade l occurs
(t_prev(l) = previous trade on i). Pools depend on trade TIMES only, so a role change never moves another factor.
Legs: Janossy ratios (n + 1) p_{n+1} / p_n as in a burst of unrestricted size law.
Level: Markov jump on a 41-point log grid, sampled by FFBS from the ARRIVAL times of all exogenous decisions
(impatient: the trade time; patient: a latent arrival sampled in its waiting interval), which are a Cox process.

usage: python ref.py --data-dir DIR --output FILE [--mode full|none|const|react|notimeout] [--nolevel] [--seed S]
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
NH = 24
Q = 41
LOGR = 3.0
LEG_W = 2.0
HB = 8
NMAX = 15
REL_LO, REL_HI = 0.05, 3.0
RB = 12
REDGE = np.exp(np.linspace(np.log(REL_LO - 0.001), np.log(REL_HI + 0.001), RB + 1))
AEDGE = np.array([0.0, 15, 30, 60, 120, 240, 480, 960, 1920, 3840, 7680, 1e9])
NA = AEDGE.size - 1
AMAX = 4 * 3600.0
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
MODES = dict(full=1, none=0, const=2, react=4, notimeout=3)


@njit(cache=False)
def build_pairs(t):
    n = t.size
    ptr = np.zeros(n + 1, np.int64)
    a = 0
    for k in range(n):
        while t[k] - t[a] > L_CUT:
            a += 1
        ptr[k + 1] = ptr[k] + k - a
    pl = np.empty(ptr[n], np.int64)
    lg = np.empty(ptr[n])
    a = 0
    m = 0
    for k in range(n):
        while t[k] - t[a] > L_CUT:
            a += 1
        for l in range(a, k):
            pl[m] = l
            lg[m] = t[k] - t[l]
            m += 1
    return ptr, pl, lg


@njit(cache=False)
def gpdf(s, cc, gg):
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return gg / cc * (1.0 + s / cc) ** (-1.0 - gg) / z


@njit(cache=False)
def gcdf(s, cc, gg):
    if s >= L_CUT:
        return 1.0
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (1.0 - (1.0 + s / cc) ** (-gg)) / z


@njit(cache=False)
def surv(a, hz, H):
    b = 0
    while b < NA - 1 and a >= AEDGE[b + 1]:
        b += 1
    return np.exp(-(H[b] + hz[b] * (a - AEDGE[b]))), hz[b]


@njit(cache=False)
def gap_integrals(t, c, prev, lam0, hz, Hc, q, pool_mode, PI, IT):
    """PI[k]: pool released by trade k; IT[k]: timeout intensity at t_k (both include q)."""
    n = t.size
    for k in range(n):
        i = c[k]
        g0 = 0.0 if prev[k] < 0 else t[prev[k]]
        tk = t[k]
        lo = max(g0, tk - AMAX)
        u_hi = tk
        sp = 0.0
        st = 0.0
        while u_hi > lo:
            age0 = tk - u_hi
            h = 5.0 if age0 < 600.0 else 20.0
            cell = int(u_hi / DT)
            if u_hi == cell * DT:
                cell -= 1
            cb = cell * DT
            u_lo = max(lo, u_hi - h, cb)
            w = u_hi - u_lo
            am = tk - 0.5 * (u_lo + u_hi)
            lv = lam0[i, max(cell, 0)]
            if pool_mode == 3:
                s, hb = 1.0, 0.0
            else:
                s, hb = surv(am, hz[i], Hc[i])
            sp += lv * s * w
            st += lv * s * hb * w
            u_hi = u_lo
        PI[k] = q[i] * sp
        IT[k] = q[i] * st


@njit(cache=False)
def sample_arrival(tk, g0, i, lam0, hz, Hc, use_f, pool_mode, u01, buf_w, buf_lo, buf_hi):
    """Arrival time of a patient decision waiting in (g0, tk], density ~ L0(u) S(tk - u) (released, aged at tk)
    or L0(u) f(tk - u) (timed out at tk)."""
    lo = max(g0, tk - AMAX)
    u_hi = tk
    m = 0
    tot = 0.0
    while u_hi > lo and m < buf_w.size:
        age0 = tk - u_hi
        h = 5.0 if age0 < 600.0 else 20.0
        cell = int(u_hi / DT)
        if u_hi == cell * DT:
            cell -= 1
        u_lo = max(lo, u_hi - h, cell * DT)
        am = tk - 0.5 * (u_lo + u_hi)
        if pool_mode == 3:
            s, hb = 1.0, 0.0
        else:
            s, hb = surv(am, hz[i], Hc[i])
        v = lam0[i, max(cell, 0)] * s * (hb if use_f else 1.0) * (u_hi - u_lo)
        tot += v
        buf_w[m] = tot
        buf_lo[m] = u_lo
        buf_hi[m] = u_hi
        m += 1
        u_hi = u_lo
    if m == 0 or tot <= 0.0:
        return tk
    x = u01[0] * tot
    for r in range(m):
        if x <= buf_w[r]:
            return buf_lo[r] + u01[1] * (buf_hi[r] - buf_lo[r])
    return buf_lo[m - 1]


@njit(cache=False)
def gibbs(t, c, cell, hb, ptr, pl, lg, lam0, B, cp, gp, pc, mixq, legh, q, rd, PI, IT, role, link, nleg,
          pool_mode, u, pE, pR, wbuf, kbuf, lbuf):
    n = t.size
    Rn = np.zeros(NMAX + 1)
    for m in range(NMAX):
        Rn[m] = (m + 1) * pc[m + 1] / max(pc[m], 1e-300)
    hw = LEG_W / HB
    p0 = pc[0]
    for k in range(n):
        if role[k] == 4:
            nleg[link[k]] -= 1
        leader = nleg[k] > 0
        i = c[k]
        L0 = lam0[i, cell[k]]
        m = 0
        if pool_mode == 0 or pool_mode == 2 or pool_mode == 4:
            wx = L0 * p0
        else:
            wx = (1.0 - q[i]) * L0 * p0
        wbuf[0] = wx; kbuf[0] = 0; lbuf[0] = -1
        tot = wx; te = 0.0; tr = 0.0
        m = 1
        if pool_mode == 1:
            v = IT[k] * p0
            wbuf[m] = v; kbuf[m] = 1; lbuf[m] = -1; tot += v; m += 1
        for pp in range(ptr[k], ptr[k + 1]):
            if m >= wbuf.size - 3:
                break
            l = pl[pp]; s = lg[pp]; j = c[l]
            v = B[i, j] * gpdf(s, cp[j], gp[j]) * p0
            wbuf[m] = v; kbuf[m] = 3; lbuf[m] = l; tot += v; te += v; m += 1
            if pool_mode != 0 and j == i and s >= REDGE[0] and s <= REDGE[RB]:
                b = 0
                while b < RB - 1 and s >= REDGE[b + 1]:
                    b += 1
                v = PI[l] * rd[i, b] / (REDGE[b + 1] - REDGE[b]) * p0
                wbuf[m] = v; kbuf[m] = 2; lbuf[m] = l; tot += v
                if pool_mode == 4:
                    te += v
                else:
                    tr += v
                m += 1
            if (not leader) and s > 0.0 and s <= LEG_W + 0.001 and role[l] != 4 and nleg[l] < NMAX:
                b = min(int(s / hw), HB - 1)
                v = Rn[nleg[l]] * mixq[j, i] * legh[b] / hw
                wbuf[m] = v; kbuf[m] = 4; lbuf[m] = l; tot += v
                if role[l] == 3 or (role[l] == 2 and pool_mode == 4):
                    te += v
                elif role[l] == 2:
                    tr += v
                m += 1
        pE[k] = te / tot
        pR[k] = tr / tot
        x = u[k] * tot
        acc = 0.0
        sel = m - 1
        for r in range(m):
            acc += wbuf[r]
            if x <= acc:
                sel = r
                break
        role[k] = kbuf[sel]; link[k] = lbuf[sel]
        if kbuf[sel] == 4:
            nleg[lbuf[sel]] += 1


@njit(cache=False)
def ffbs(cnt, phicell, Lq, prior, p, uj, up, Lidx):
    nI, nc = cnt.shape
    lq = np.log(Lq)
    al = np.empty((nc, Q))
    jumps = 0.0; ss = 0.0; nd = 0.0
    for i in range(nI):
        for s in range(nc):
            mx = -1e300
            for g in range(Q):
                v = cnt[i, s] * lq[g] - Lq[g] * phicell[i, s] * DT
                al[s, g] = v
                if v > mx:
                    mx = v
            for g in range(Q):
                al[s, g] = np.exp(al[s, g] - mx)
        z = 0.0
        for g in range(Q):
            al[0, g] *= prior[g]; z += al[0, g]
        for g in range(Q):
            al[0, g] /= z
        for s in range(1, nc):
            z = 0.0
            for g in range(Q):
                al[s, g] *= (1 - p) * al[s - 1, g] + p * prior[g]; z += al[s, g]
            for g in range(Q):
                al[s, g] /= z
        x = up[i, nc - 1]; acc = 0.0; cur = Q - 1
        for g in range(Q):
            acc += al[nc - 1, g]
            if x <= acc:
                cur = g; break
        Lidx[i, nc - 1] = cur
        for s in range(nc - 2, -1, -1):
            stay = (1 - p) * al[s, cur]
            jp = p * prior[cur]
            if uj[i, s] < jp / (jp + stay):
                jumps += 1.0; ss += lq[cur] ** 2; nd += 1.0
                x = up[i, s]; acc = 0.0; nx = Q - 1
                for g in range(Q):
                    acc += al[s, g]
                    if x <= acc:
                        nx = g; break
                cur = nx
            Lidx[i, s] = cur
        ss += lq[Lidx[i, 0]] ** 2; nd += 1.0
    return jumps, ss, nd


@njit(cache=False)
def kobj(x, lags, cens):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for s in lags:
        v += np.log(max(gpdf(s, cc, gg), 1e-300))
    mm = 0.0
    for b in cens:
        mm += gcdf(b, cc, gg)
    return -(v - lags.size * np.log(mm))


@njit(cache=False)
def exposure(c, cens, cp, gp):
    out = np.zeros(D)
    for l in range(c.size):
        out[c[l]] += gcdf(cens[l], cp[c[l]], gp[c[l]])
    return out


@njit(cache=False)
def arrivals(t, c, prev, role, link, lam0, hz, Hc, pool_mode, U, cntc, ev, ex, bw, blo, bhi):
    """Sample a latent arrival for every patient primary; add intents to the level counts; patience data."""
    n = t.size
    for k in range(n):
        r = role[k]
        i = c[k]
        if r == 0:
            cntc[i, min(int(t[k] / DT), cntc.shape[1] - 1)] += 1.0
        elif r == 1 or (r == 2 and (pool_mode == 1 or pool_mode == 3)):
            if r == 1:
                end = t[k]; g0 = 0.0 if prev[k] < 0 else t[prev[k]]
            else:
                l = link[k]; end = t[l]; g0 = 0.0 if prev[l] < 0 else t[prev[l]]
            uu = sample_arrival(end, g0, i, lam0, hz, Hc, r == 1, pool_mode, U[k], bw, blo, bhi)
            cntc[i, min(int(uu / DT), cntc.shape[1] - 1)] += 1.0
            a = end - uu
            for b in range(NA):
                lo = AEDGE[b]; hi = AEDGE[b + 1]
                if a <= lo:
                    break
                ex[i, b] += min(a, hi) - lo
                if r == 1 and a <= hi:
                    ev[i, b] += 1.0


def fit(data_dir, mode="full", nolevel=False, sweeps=300, seed=0, verbose=False):
    pool_mode = MODES[mode]
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(f"{data_dir}/trades.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0
    c = tr["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    n = t.size; T = t1 - t0
    nc = int(np.ceil(T / DT))
    cell = np.minimum((t / DT).astype(np.int64), nc - 1)
    hcell = (((np.arange(nc) + 0.5) * DT + t0) % DAY / 3600.0).astype(np.int64) % NH
    prev = np.full(n, -1, np.int64)
    last = np.full(D, -1, np.int64)
    for k in range(n):
        prev[k] = last[c[k]]; last[c[k]] = k
    cens = T - t
    ptr, pl, lg = build_pairs(t)
    nI = np.bincount(c, minlength=D).astype(float)
    # parameters
    B = np.full((D, D), 0.08); cp = np.full(D, 6.0); gp = np.full(D, 0.6)
    pc = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    mixq = np.full((D, D), 1.0 / D); legh = np.full(HB, 1.0 / HB)
    q = np.full(D, 0.3 if pool_mode in (1, 3) else 0.0)
    hz = np.full((D, NA), 1.0 / 300.0)
    rd = np.full((D, RB), 1.0 / RB)
    amp_c = np.full(D, 0.05)
    phi = np.repeat((0.4 * nI / T)[:, None], NH, 1)
    lgrid = np.linspace(-LOGR, LOGR, Q); Lq = np.exp(lgrid)
    sig = 0.5; pj = 1 - np.exp(-DT / 1800.0)
    Lidx = np.full((D, nc), Q // 2, np.int64)
    role = np.zeros(n, np.int64); link = np.full(n, -1, np.int64); nleg = np.zeros(n, np.int64)
    pE = np.zeros(n); pR = np.zeros(n)
    PI = np.zeros(n); IT = np.zeros(n)
    wbuf = np.zeros(16384); kbuf = np.zeros(16384, np.int64); lbuf = np.zeros(16384, np.int64)
    bw = np.zeros(20000); blo = np.zeros(20000); bhi = np.zeros(20000)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); accR = np.zeros(D); na = 0
    tic = time.time()
    for sw in range(sweeps):
        lam0 = Lq[Lidx] * phi[:, hcell]
        Hc = np.zeros((D, NA))
        Hc[:, 1:] = np.cumsum(hz[:, :-1] * np.diff(AEDGE)[None, :-1], axis=1)
        if pool_mode in (1, 3):
            gap_integrals(t, c, prev, lam0, hz, Hc, q, pool_mode, PI, IT)
        elif pool_mode in (2, 4):
            PI[:] = amp_c[c]; IT[:] = 0.0
        gibbs(t, c, cell, cell, ptr, pl, lg, lam0, B, cp, gp, pc, mixq, legh, q, rd, PI, IT,
              role, link, nleg, pool_mode, rng.uniform(size=n), pE, pR, wbuf, kbuf, lbuf)
        cntc = np.zeros((D, nc)); ev = np.zeros((D, NA)); ex = np.zeros((D, NA))
        arrivals(t, c, prev, role, link, lam0, hz, Hc, pool_mode, rng.uniform(size=(n, 2)), cntc, ev, ex, bw, blo, bhi)
        # level
        if not nolevel:
            prior = np.exp(-0.5 * (lgrid / sig) ** 2); prior /= prior.sum()
            jumps, ss, nd = ffbs(cntc, phi[:, hcell], Lq, prior, pj, rng.uniform(size=(D, nc)),
                                 rng.uniform(size=(D, nc)), Lidx)
            sig = float(np.sqrt(ss / nd)); pj = min(max(jumps / (D * (nc - 1)), 1e-6), 0.5)
        else:
            Lidx[:] = Q // 2
        # M-step
        num = np.zeros((D, NH)); den = np.zeros((D, NH))
        for i in range(D):
            np.add.at(num[i], hcell, cntc[i]); np.add.at(den[i], hcell, Lq[Lidx[i]] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        nX = np.bincount(c[role == 0], minlength=D); nT = np.bincount(c[role == 1], minlength=D)
        nR = np.bincount(c[role == 2], minlength=D)
        if pool_mode in (1, 3):
            q = np.clip((nT + nR) / np.maximum(nX + nT + nR, 1), 1e-4, 0.999)
        if pool_mode == 1:
            hz = (ev + 0.1) / (ex + 0.1 * 300.0)
        if pool_mode in (2, 4):
            amp_c = np.maximum(nR / nI, 1e-5)
        if pool_mode != 0:
            for i in range(D):
                sel = (role == 2) & (c == i)
                s = t[sel] - t[link[sel]]
                h = np.histogram(s, REDGE)[0] + 0.2
                rd[i] = h / h.sum()
        ch = role == 3
        pa = link[ch]; lag = t[ch] - t[pa]
        for j in range(D):
            sel = c[pa] == j
            if sel.sum() >= 5:
                res = minimize(kobj, np.log([cp[j], gp[j]]), args=(lag[sel], cens[c == j]), method="L-BFGS-B",
                               bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],
                               options={"maxiter": 20})
                cp[j], gp[j] = np.exp(res.x)
        ex_b = exposure(c, cens, cp, gp)
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pa]), 1.0)
        B = cnt / np.maximum(ex_b[None, :], 1e-12)
        prim = role != 4
        hist = np.bincount(nleg[prim], minlength=NMAX + 1)[:NMAX + 1] + 0.5
        pc = hist / hist.sum()
        fo = role == 4; pf = link[fo]
        mq = np.zeros((D, D)); np.add.at(mq, (c[pf], c[fo]), 1.0); mq += 0.5
        mixq = mq / mq.sum(1, keepdims=True)
        hh = np.bincount(np.minimum(((t[fo] - t[pf]) / (LEG_W / HB)).astype(int), HB - 1), minlength=HB) + 0.5
        legh = hh / hh.sum()
        if sw >= burn:
            Mb = (np.arange(NMAX + 1) * pc).sum() * mixq.T
            accA += (np.eye(D) + Mb) @ B
            accF += np.bincount(c, weights=pE, minlength=D) / nI
            accR += np.bincount(c, weights=pR, minlength=D) / nI
            na += 1
        if verbose and sw % 25 == 0:
            print(sw, round(time.time() - tic, 1), "q", q.round(3), "nT", nT, "nR", nR, "rho",
                  round(float(max(abs(np.linalg.eigvals((np.eye(D) + (np.arange(NMAX + 1) * pc).sum() * mixq.T) @ B)))), 3),
                  flush=True)
    A = accA / na
    f = accF / na
    r = accR / na
    meanpat = [float(np.sum(np.exp(-np.r_[0.0, np.cumsum(hz[i, :-1] * np.diff(AEDGE)[:-1])]) *
                            (1 - np.exp(-hz[i] * np.diff(AEDGE))) / hz[i])) for i in range(D)]
    return dict(branching_matrix=A.round(6).tolist(), endogenous_fraction=f.round(6).tolist(),
                released_fraction=r.round(6).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))),
                q=q.round(4).tolist(), mean_patience=np.round(meanpat, 1).tolist(), c=cp.round(2).tolist(),
                gamma=gp.round(3).tolist(), B=B.round(4).tolist(), sigma=round(sig, 3), dwell=round(DT / pj, 1),
                seconds=round(time.time() - tic, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", default="full", choices=list(MODES))
    ap.add_argument("--nolevel", action="store_true")
    ap.add_argument("--sweeps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    out = fit(a.data_dir, a.mode, a.nolevel, a.sweeps, a.seed, a.verbose)
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=1)
