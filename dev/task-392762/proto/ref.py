"""Reference estimator (proto) for anticipated-block reflexivity (#392762).

Latent role of every trade:
  0  primary trade of an exogenous decision (Cox process, rate L_i(t) phi_i(hour))
  1  leg: a later trade of the burst of an earlier primary trade (0.01-2 s after it)
  2  primary trade of an evoked decision (parent: an earlier trade within 600 s, power-law delay)
  3  anticipatory trade: a single-trade decision whose parent is a LATER exogenous block (a primary trade of role 0
     with at least one leg) 2-60 s after it
Complete-data likelihood = product of Poisson / finite-cluster densities; the role vector is sampled by Gibbs sweeps
in time order (stochastic EM).  Every unrestricted law enters by its Janossy ratios: a burst with n legs gains one
with (n + 1) p_{n+1} / p_n, a block with m anticipatory trades gains one with (m + 1) r_{m+1} / r_m, and a decision
that BECOMES a block (first leg of an exogenous primary) pays r_0, the probability of no anticipation (non-local
factor: the role of one trade changes the anticipation term of another decision).

Control modes (bench only): --antic none|blocks|bursts|exo  (blocks = correct), --nocomp (drop the r_0 factor),
--nolevel (level fixed at 1).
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
CUT = 600.0
DAY = 86400.0
LEG_A, LEG_B = 0.0085, 2.0015          # recorded leg lags (true window 0.01-2 s, ms rounding)
LEAD_A, LEAD_B = 1.9985, 60.0015       # recorded anticipation leads (true window 2-60 s)
NLEG = 15                              # cap on legs per burst
NANT = 15                              # cap on anticipatory trades per block
HL = 8                                 # leg-delay histogram bins
HA = 12                                # lead histogram bins
DT = 60.0
QL = 37
LOGR = 2.7
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9


@njit(cache=False)
def neighbours(t):
    """CSR lists: earlier trades within CUT (lags), later trades with lead in the anticipation window."""
    N = t.shape[0]
    bp = np.zeros(N + 1, np.int64)
    lo = 0
    for k in range(N):
        while t[k] - t[lo] > CUT:
            lo += 1
        bp[k + 1] = bp[k] + (k - lo)
    bi = np.empty(bp[N], np.int64); bl = np.empty(bp[N])
    lo = 0; w = 0
    for k in range(N):
        while t[k] - t[lo] > CUT:
            lo += 1
        for l in range(k - 1, lo - 1, -1):
            bi[w] = l; bl[w] = t[k] - t[l]; w += 1
    fp = np.zeros(N + 1, np.int64)
    hi = 0
    for k in range(N):
        cnt = 0
        z = k + 1
        while z < N and t[z] - t[k] <= LEAD_B:
            if t[z] - t[k] >= LEAD_A:
                cnt += 1
            z += 1
        fp[k + 1] = fp[k] + cnt
    fi = np.empty(fp[N], np.int64); fl = np.empty(fp[N])
    w = 0
    for k in range(N):
        z = k + 1
        while z < N and t[z] - t[k] <= LEAD_B:
            d = t[z] - t[k]
            if d >= LEAD_A:
                fi[w] = z; fl[w] = d; w += 1
            z += 1
    return bp, bi, bl, fp, fi, fl


@njit(cache=False)
def lomax_pdf(s, c, g):
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    return g / (c * z) * (1.0 + s / c) ** (-1.0 - g)


@njit(cache=False)
def lomax_cdf(x, c, g):
    if x >= CUT:
        return 1.0
    return (1.0 - (1.0 + x / c) ** (-g)) / (1.0 - (1.0 + CUT / c) ** (-g))


@njit(cache=False)
def eligible(mode, lab, nleg):
    if mode == 1:
        return lab == 0 and nleg > 0
    if mode == 2:
        return (lab == 0 or lab == 2) and nleg > 0
    if mode == 3:
        return lab == 0
    return False


@njit(cache=False)
def sweep(t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, r, aq, ah, mode, comp,
          lab, par, nleg, nant, u, pend, pant):
    N = t.shape[0]
    hw = (LEG_B - LEG_A) / HL; aw = (LEAD_B - LEAD_A) / HA
    Rl = np.zeros(NLEG + 1)
    for n in range(NLEG):
        Rl[n] = (n + 1) * p[n + 1] / max(p[n], 1e-300)
    Ra = np.zeros(NANT + 1)
    for m in range(NANT):
        Ra[m] = (m + 1) * r[m + 1] / max(r[m], 1e-300)
    r0 = r[0] if comp else 1.0
    MAXC = 4096
    wt = np.empty(MAXC); kd = np.empty(MAXC, np.int64); wh = np.empty(MAXC, np.int64)
    for k in range(N):
        i = c[k]
        # ---- detach k from the decision it currently joins
        if lab[k] == 1:
            l = par[k]
            if nant[l] > 0 and nleg[l] == 1 and eligible(mode, lab[l], 1) and not eligible(mode, lab[l], 0):
                pend[k] = 1.0 if lab[l] == 2 else 0.0      # pinned: its primary keeps anticipatory trades
                pant[k] = 0.0
                continue
            nleg[l] -= 1
        elif lab[k] == 3:
            nant[par[k]] -= 1
        own_single = nleg[k] == 0 and nant[k] == 0
        pk0 = p[0] if nleg[k] == 0 else 1.0
        m = 0; tot = 0.0; ten = 0.0; tan = 0.0
        # exogenous primary
        e0 = eligible(mode, 0, nleg[k])
        if e0 or nant[k] == 0:
            v = lev[i, step[k]] * phi[i, hb[k]] * pk0
            if e0:
                v *= r[nant[k]] / (1.0 if comp else r[0])
            wt[m] = v; kd[m] = 0; wh[m] = -1; tot += v; m += 1
        e2 = eligible(mode, 2, nleg[k])
        ok2 = e2 or nant[k] == 0
        f2 = pk0 * (r[nant[k]] / (1.0 if comp else r[0]) if e2 else 1.0)
        for pp in range(bp[k], bp[k + 1]):
            if m >= MAXC - 2:
                break
            l = bi[pp]; s = bl[pp]; j = c[l]
            if ok2:
                v = B[i, j] * lomax_pdf(s, kc[j], kg[j]) * f2
                wt[m] = v; kd[m] = 2; wh[m] = l; tot += v; ten += v; m += 1
            if own_single and s >= LEG_A and s <= LEG_B and (lab[l] == 0 or lab[l] == 2) and nleg[l] < NLEG:
                b = min(int((s - LEG_A) / hw), HL - 1)
                v = Rl[nleg[l]] * q[j, i] * h[b] / hw
                if (not eligible(mode, lab[l], nleg[l])) and eligible(mode, lab[l], nleg[l] + 1):
                    v *= r0
                wt[m] = v; kd[m] = 1; wh[m] = l; tot += v; m += 1
                if lab[l] == 2:
                    ten += v
        if own_single and mode > 0:
            for pp in range(fp[k], fp[k + 1]):
                if m >= MAXC - 1:
                    break
                z = fi[pp]
                if eligible(mode, lab[z], nleg[z]) and nant[z] < NANT:
                    b = min(int((fl[pp] - LEAD_A) / aw), HA - 1)
                    v = Ra[nant[z]] * aq[c[z], i] * ah[b] / aw
                    wt[m] = v; kd[m] = 3; wh[m] = z; tot += v; tan += v; m += 1
        pend[k] = ten / tot; pant[k] = tan / tot
        x = u[k] * tot; acc = 0.0; s_ = m - 1
        for a in range(m):
            acc += wt[a]
            if x <= acc:
                s_ = a; break
        lab[k] = kd[s_]; par[k] = wh[s_]
        if kd[s_] == 1:
            nleg[wh[s_]] += 1
        elif kd[s_] == 3:
            nant[wh[s_]] += 1


@njit(cache=False)
def level_ffbs(cnt, phi, sbin, grid, prior, pj, ua, ub, idx):
    """Markov-refresh level on a log grid: per step keep the value with probability 1 - pj, else redraw from the
    prior. Forward filter, backward sample. Returns (refresh count, sum of squared log values over draws, draws)."""
    nst = cnt.shape[1]; Q = grid.shape[0]
    lg = np.log(grid)
    F = np.empty((nst, Q))
    nref = 0.0; ss = 0.0; nd = 0.0
    for i in range(D):
        for s in range(nst):
            e = phi[i, sbin[s]] * DT
            best = -1e300
            for a in range(Q):
                v = cnt[i, s] * lg[a] - grid[a] * e
                F[s, a] = v
                if v > best:
                    best = v
            for a in range(Q):
                F[s, a] = np.exp(F[s, a] - best)
        z = 0.0
        for a in range(Q):
            F[0, a] *= prior[a]; z += F[0, a]
        for a in range(Q):
            F[0, a] /= z
        for s in range(1, nst):
            z = 0.0
            for a in range(Q):
                F[s, a] *= (1.0 - pj) * F[s - 1, a] + pj * prior[a]; z += F[s, a]
            for a in range(Q):
                F[s, a] /= z
        x = ua[i, nst - 1]; acc = 0.0; cur = Q - 1
        for a in range(Q):
            acc += F[nst - 1, a]
            if x <= acc:
                cur = a; break
        idx[i, nst - 1] = cur
        for s in range(nst - 2, -1, -1):
            keep = (1.0 - pj) * F[s, cur]
            jump = pj * prior[cur]
            if ub[i, s] * (keep + jump) < jump:
                nref += 1.0; ss += lg[cur] ** 2; nd += 1.0
                x = ua[i, s]; acc = 0.0; nxt = Q - 1
                for a in range(Q):
                    acc += F[s, a]
                    if x <= acc:
                        nxt = a; break
                cur = nxt
            idx[i, s] = cur
        ss += lg[idx[i, 0]] ** 2; nd += 1.0
    return nref, ss, nd


@njit(cache=False)
def kernel_negll(x, lags, expo):
    """Minus the profile log-likelihood of (log c, gamma) for one parent instrument and its gradient."""
    c = np.exp(x[0]); g = x[1]
    n = lags.shape[0]
    sla = 0.0; ssa = 0.0
    for s in lags:
        a = 1.0 + s / c
        sla += np.log(a); ssa += s / a
    sn = 0.0; sng = 0.0; snc = 0.0
    for e in expo:
        xx = min(e, CUT)
        a = 1.0 + xx / c
        ag = a ** (-g)
        sn += 1.0 - ag
        sng += ag * np.log(a)
        snc += xx * ag / a
    F = n * np.log(g) - n * np.log(c) - (1.0 + g) * sla - n * np.log(sn)
    dg = n / g - sla - n * sng / sn
    dc = -n / c + (1.0 + g) / (c * c) * ssa + n * g / (c * c * sn) * snc
    out = np.empty(2)
    out[0] = -dc * c
    out[1] = -dg
    return -F, out


def fit(data_dir, sweeps=400, seed=0, mode=1, comp=True, nolevel=False, verbose=False):
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rc = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rc["start"].iloc[0]), float(rc["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0
    c = tr["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t = np.ascontiguousarray(t[o]); c = np.ascontiguousarray(c[o])
    N = t.shape[0]; T = t1 - t0
    nst = int(np.ceil(T / DT))
    step = np.minimum((t // DT).astype(np.int64), nst - 1)
    hb = (((t + t0) % DAY) // 3600.0).astype(np.int64) % 24
    sbin = ((((np.arange(nst) + 0.5) * DT + t0) % DAY) // 3600.0).astype(np.int64) % 24
    expo = T - t
    bp, bi, bl, fp, fi, fl = neighbours(t)
    nby = np.bincount(c, minlength=D).astype(float)

    B = np.full((D, D), 0.08); kc = np.full(D, 6.0); kg = np.full(D, 0.6)
    p = np.r_[0.7, np.full(NLEG, 0.3 / NLEG)]
    q = np.full((D, D), 1.0 / D); h = np.full(HL, 1.0 / HL)
    r = np.r_[0.5, np.full(NANT, 0.5 / NANT)]
    aq = np.full((D, D), 1.0 / D); ah = np.full(HA, 1.0 / HA)
    phi = np.repeat((0.35 * nby / T)[:, None], 24, 1)
    grid = np.exp(np.linspace(-LOGR, LOGR, QL)); sig = 0.5; pj = DT / 1800.0
    lidx = np.full((D, nst), QL // 2, np.int64)
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64)
    nleg = np.zeros(N, np.int64); nant = np.zeros(N, np.int64)
    pend = np.zeros(N); pant = np.zeros(N)
    burn = sweeps // 2
    acc = {k: 0.0 for k in ("A", "Anoinh", "B", "f", "fnoinh", "a")}
    nacc = 0
    hw = (LEG_B - LEG_A) / HL; aw = (LEAD_B - LEAD_A) / HA
    for sw in range(sweeps):
        lev = grid[lidx] if not nolevel else np.ones((D, nst))
        sweep(t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, r, aq, ah, mode, comp,
              lab, par, nleg, nant, rng.uniform(size=N), pend, pant)
        # ---- level and daily profile from the exogenous decisions
        ex = lab == 0
        cnt = np.zeros((D, nst)); np.add.at(cnt, (c[ex], step[ex]), 1.0)
        if not nolevel:
            prior = np.exp(-0.5 * (np.log(grid) / sig) ** 2); prior /= prior.sum()
            nref, ss, nd = level_ffbs(cnt, phi, sbin, grid, prior, pj, rng.uniform(size=(D, nst)),
                                      rng.uniform(size=(D, nst)), lidx)
            sig = float(np.sqrt(ss / nd)); pj = float(min(max(nref / (D * (nst - 1)), 1e-6), 0.5))
            lev = grid[lidx]
        num = np.zeros((D, 24)); np.add.at(num, (c[ex], hb[ex]), 1.0)
        den = np.zeros((D, 24))
        for i in range(D):
            np.add.at(den[i], sbin, lev[i] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        # ---- evocation: kernel and decision-level matrix
        ev = np.flatnonzero(lab == 2); pa = par[ev]; lg = t[ev] - t[pa]
        for j in range(D):
            sel = c[pa] == j
            if sel.sum() < 5:
                continue
            res = minimize(kernel_negll, np.array([np.log(kc[j]), kg[j]]), args=(lg[sel], expo[c == j]), jac=True,
                           method="L-BFGS-B", bounds=[(np.log(C_LO), np.log(C_HI)), (G_LO, G_HI)],
                           options={"maxiter": 40})
            kc[j], kg[j] = float(np.exp(res.x[0])), float(res.x[1])
        mass = np.zeros(D)
        for j in range(D):
            e = expo[c == j]
            mass[j] = np.sum(1.0 - (1.0 + np.minimum(e, CUT) / kc[j]) ** (-kg[j])) / (1.0 - (1.0 + CUT / kc[j]) ** (-kg[j]))
        nev = np.zeros((D, D)); np.add.at(nev, (c[ev], c[pa]), 1.0)
        B = (nev + 0.5 / D) / np.maximum(mass[None, :], 1e-9)
        # ---- bursts
        prim = (lab == 0) | (lab == 2)
        hp = np.bincount(np.minimum(nleg[prim], NLEG), minlength=NLEG + 1).astype(float) + 0.5
        p = hp / hp.sum()
        lg_ = np.flatnonzero(lab == 1); pl_ = par[lg_]
        qq = np.zeros((D, D)); np.add.at(qq, (c[pl_], c[lg_]), 1.0); qq += 0.5
        q = qq / qq.sum(1, keepdims=True)
        hh = np.bincount(np.minimum(((t[lg_] - t[pl_] - LEG_A) / hw).astype(np.int64), HL - 1), minlength=HL) + 0.5
        h = hh / hh.sum()
        # ---- anticipation
        if mode > 0:
            if mode == 1:
                el = (lab == 0) & (nleg > 0)
            elif mode == 2:
                el = prim & (nleg > 0)
            else:
                el = lab == 0
            hr = np.bincount(np.minimum(nant[el], NANT), minlength=NANT + 1).astype(float) + 0.5
            r = hr / hr.sum()
            an = np.flatnonzero(lab == 3); za = par[an]
            aa = np.zeros((D, D)); np.add.at(aa, (c[za], c[an]), 1.0); aa += 0.5
            aq = aa / aa.sum(1, keepdims=True)
            ha = np.bincount(np.minimum(((t[za] - t[an] - LEAD_A) / aw).astype(np.int64), HA - 1), minlength=HA) + 0.5
            ah = ha / ha.sum()
        # ---- estimates
        if sw >= burn:
            Ainh = nev.copy()
            ev_legs = lg_[lab[pl_] == 2]
            np.add.at(Ainh, (c[ev_legs], c[par[par[ev_legs]]]), 1.0)
            acc["A"] = acc["A"] + Ainh / mass[None, :]
            acc["Anoinh"] = acc["Anoinh"] + nev / mass[None, :]
            acc["B"] = acc["B"] + B
            acc["f"] = acc["f"] + np.bincount(c, weights=pend, minlength=D) / nby
            pev = np.zeros(N)                                                # noinherit: evoked primaries only
            pev[lab == 2] = 1.0
            acc["fnoinh"] = acc["fnoinh"] + np.bincount(c, weights=pev, minlength=D) / nby
            acc["a"] = acc["a"] + np.bincount(c, weights=pant, minlength=D) / nby
            nacc += 1
        if verbose and sw % 50 == 0:
            print(sw, "lab", np.bincount(lab, minlength=4), "B", B.round(3).tolist(), "r0", round(r[0], 3), flush=True)
    out = {k: (v / nacc) for k, v in acc.items()}
    A = out["A"]
    return dict(A=A.round(5).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=out["f"].round(5).tolist(),
                a=out["a"].round(5).tolist(), Anoinh=out["Anoinh"].round(5).tolist(),
                rho_noinh=float(max(abs(np.linalg.eigvals(out["Anoinh"])))), fnoinh=out["fnoinh"].round(5).tolist(),
                B=out["B"].round(5).tolist(), c=kc.round(3).tolist(), gamma=kg.round(4).tolist(),
                p=p.round(4).tolist(), r=r.round(4).tolist(), aq=aq.round(3).tolist(), ah=ah.round(3).tolist(),
                q=q.round(3).tolist(), h=h.round(3).tolist(), sigma=round(sig, 3), dwell=round(DT / pj, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--sweeps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--antic", default="blocks", choices=["none", "blocks", "bursts", "exo"])
    ap.add_argument("--nocomp", action="store_true")
    ap.add_argument("--nolevel", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    t_start = time.time()
    res = fit(a.data_dir, a.sweeps, a.seed, {"none": 0, "blocks": 1, "bursts": 2, "exo": 3}[a.antic],
              not a.nocomp, a.nolevel, a.verbose)
    res["seconds"] = round(time.time() - t_start, 1)
    with open(a.output, "w") as fh:
        json.dump(res, fh, indent=1)
