"""Configurable stochastic-EM engine for the science controls and the structurally independent comparator
(task 381774). A separate implementation of the reference's model (../estimate.py) in which each
ingredient can be switched:

  level : mjp   Markov jump level on a log grid (the reference's model)
          none  no activity level (daily profile only)
          hour  a free level per clock hour of the record (fixed effects)
          mmpp  12-state Markov-modulated level, free values and transitions (Baum-Welch), persistence bound,
                one path sampled from its posterior per sweep (as #393534's comparator)
  unrec : latent       latent unrecorded calls (correct)
          none         no unrecorded species
          meanfield    first-order treatment: a constant extra rate kappa_i of calls "evoked by the unrecorded
                       species", additive to the exogenous rate and counted as evoked
          sharedlevel  the unrecorded species absorbed into a SHARED fast level (common factor across the
                       species, free switching per 60-s step); its calls count as exogenous
  cm    : exact   co-evoked clusters with a free count law (Janossy ratios), as the reference
          poisson co-evoked clusters in mean field (Poisson count law)
          censor2 no co-evoked term; lags <= 2 s are not allowed as responses, A corrected by the stated
                  kernel's mass beyond 2 s, expected short-lag responses added to the fraction
  events: mh    unrecorded-call times by independence MH (the reference's move)
          grid  griddy Gibbs on 200 randomly shifted quantile points of the first child's kernel
  umstep: ztp   zero-truncated Poisson closed form (the reference's M-step for mu_u, B)
          full  numerical maximisation of the augmented likelihood over (B, c_u, gamma_u), mu_u profiled,
                with the end-of-record censoring of the children
  Every configuration with latent unrecorded calls (except cm = censor2) also runs the reference's split / merge
  moves (estimate.block_moves) after the time moves, as the reference does.
  exact_end: new unrecorded call weight integrated exactly over its time (end-of-record factor), with an
             exact rejection draw of its time
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import estimate as R  # noqa: E402  the reference (shared numerics: pairs, kernel, event buckets)

D = 3
L_CUT = R.L_CUT
DAY = R.DAY
K = 24
HB = 8
BW = R.BW
C_LO, C_HI, G_LO, G_HI = R.C_LO, R.C_HI, R.G_LO, R.G_HI
LEAVE_MAX = 60.0 / 1200.0
KS = 12

gdens = R.gdens
gcdf = R.gcdf
tl_draw = R.tl_draw
ev_add = R.ev_add
ev_unlink = R.ev_unlink


@njit(cache=False)
def seed_numba(s):
    np.random.seed(s)


@njit(cache=False)
def ffbs_gen(cnt, expo, Lq, pri, p, u_jump, u_pick, Lidx):
    """Markov-jump level paths (keep with 1 - p, else redraw from pri) for every row of cnt / expo."""
    S, nsteps = cnt.shape
    Qn = Lq.shape[0]
    logL = np.log(Lq)
    jumps = 0.0; ss2 = 0.0; ndraw = 0.0
    al = np.zeros((nsteps, Qn))
    for i in range(S):
        for t in range(nsteps):
            mx = -1e300
            for q in range(Qn):
                v = cnt[i, t] * logL[q] - Lq[q] * expo[i, t]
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
def baum_welch(cnt, expo, Lk, P, pi0, u):
    """Baum-Welch pass of a K-state MMPP for one species; returns a posterior path, new Lk, P, pi0."""
    T = cnt.shape[0]; Kk = Lk.shape[0]
    al = np.zeros((T, Kk)); be = np.zeros((T, Kk)); em = np.zeros((T, Kk))
    for t in range(T):
        mx = -1e300
        for k in range(Kk):
            v = cnt[t] * np.log(Lk[k]) - Lk[k] * expo[t]
            em[t, k] = v
            if v > mx:
                mx = v
        for k in range(Kk):
            em[t, k] = np.exp(em[t, k] - mx)
    tot = 0.0
    for k in range(Kk):
        al[0, k] = pi0[k] * em[0, k]; tot += al[0, k]
    for k in range(Kk):
        al[0, k] /= tot
    for t in range(1, T):
        tot = 0.0
        for k in range(Kk):
            v = 0.0
            for j in range(Kk):
                v += al[t - 1, j] * P[j, k]
            al[t, k] = v * em[t, k]; tot += al[t, k]
        for k in range(Kk):
            al[t, k] /= tot
    for k in range(Kk):
        be[T - 1, k] = 1.0
    xi = np.zeros((Kk, Kk))
    for t in range(T - 2, -1, -1):
        tot = 0.0
        for j in range(Kk):
            v = 0.0
            for k in range(Kk):
                v += P[j, k] * em[t + 1, k] * be[t + 1, k]
            be[t, j] = v; tot += v
        for j in range(Kk):
            be[t, j] /= tot
        z = 0.0
        for j in range(Kk):
            for k in range(Kk):
                z += al[t, j] * P[j, k] * em[t + 1, k] * be[t + 1, k]
        for j in range(Kk):
            for k in range(Kk):
                xi[j, k] += al[t, j] * P[j, k] * em[t + 1, k] * be[t + 1, k] / z
    num = np.zeros(Kk); den = np.zeros(Kk); g0 = np.zeros(Kk)
    for t in range(T):
        tot = 0.0
        for k in range(Kk):
            tot += al[t, k] * be[t, k]
        for k in range(Kk):
            g = al[t, k] * be[t, k] / tot
            num[k] += g * cnt[t]; den[k] += g * expo[t]
            if t == 0:
                g0[k] = g
    EL = np.zeros(T)
    acc = 0.0; cur = Kk - 1
    for k in range(Kk):
        acc += al[T - 1, k]
        if u[T - 1] <= acc:
            cur = k; break
    EL[T - 1] = Lk[cur]
    w = np.zeros(Kk)
    for t in range(T - 2, -1, -1):
        tot = 0.0
        for k in range(Kk):
            w[k] = al[t, k] * P[k, cur]; tot += w[k]
        x = u[t] * tot; acc = 0.0; nk = Kk - 1
        for k in range(Kk):
            acc += w[k]
            if x <= acc:
                nk = k; break
        cur = nk
        EL[t] = Lk[cur]
    Lnew = np.empty(Kk)
    for k in range(Kk):
        Lnew[k] = (num[k] + 0.05) / (den[k] + 0.05 / Lk[k])
    Pn = np.empty((Kk, Kk))
    for j in range(Kk):
        s = 0.0
        for k in range(Kk):
            Pn[j, k] = xi[j, k] + 0.1
            s += Pn[j, k]
        for k in range(Kk):
            Pn[j, k] /= s
        off = 1.0 - Pn[j, j]
        if off > LEAVE_MAX:
            for k in range(Kk):
                if k != j:
                    Pn[j, k] *= LEAVE_MAX / off
            Pn[j, j] = 1.0 - LEAVE_MAX
    return EL, Lnew, Pn, g0 * 0.9 + 0.1 / Kk


@njit(cache=False)
def new_weight(tk, T, S, cu, gu, exact_end):
    """mu-free weight of opening a new unrecorded call for a recorded call at tk (times B_i, mu_u outside):
    int_0^up exp(-S G(T - tk + d)) g(d) dd, up = min(tk, 600)."""
    up = min(tk, L_CUT)
    Gup = gcdf(up, cu, gu)
    if not exact_end or T - tk >= L_CUT:
        return np.exp(-S * gcdf(T - tk, cu, gu)) * Gup
    m = 40; acc = 0.0
    for j in range(m):
        d = tl_draw((j + 0.5) / m, up, cu, gu)
        acc += np.exp(-S * gcdf(T - tk + d, cu, gu))
    return Gup * acc / m


@njit(cache=False)
def gibbs_e(t, c, step, binidx, kptr, pl, lag, Lval, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol, u, u2,
            pchild, T, Bu, muu, cu, gu, ev_t, ev_n, ev_b, bk, bkn, free, nfree, umode, kappa, lo, cm_on, Wc,
            nmax, exact_end):
    """Labels: 0 exogenous leader, 1 co-evoked follower, 2 response to a recorded call, 3 child of a latent
    unrecorded call, 5 mean-field unrecorded child (constant rate kappa_i, counted as evoked)."""
    N = c.shape[0]; hw = Wc / HB
    S = Bu[0] + Bu[1] + Bu[2]
    Rr = np.zeros(nmax + 1)
    for n in range(nmax):
        Rr[n] = (n + 1) * pcount[n + 1] / max(pcount[n], 1e-300)
    wbuf = np.zeros(4096); kind = np.zeros(4096, np.int64); who = np.zeros(4096, np.int64)
    nb = bkn.shape[0]
    for k in range(N):
        if lab[k] == 0 and nfol[k] > 0:
            pchild[k] = 0.0
            continue
        if lab[k] == 1:
            nfol[par[k]] -= 1
        elif lab[k] == 3:
            e = par[k]; ev_n[e] -= 1
            if ev_n[e] == 0:
                ev_unlink(e, ev_b, bk, bkn); free[nfree] = e; nfree += 1
        i = c[k]; tk = t[k]
        wbuf[0] = Lval[i, step[k]] * phi[i, binidx[k]] * pcount[0]; kind[0] = 0; who[0] = -1
        tot = wbuf[0]; tch = 0.0
        m = 1
        for pp in range(kptr[k], kptr[k + 1]):
            if m >= 4000:
                break
            l = pl[pp]; j = c[l]
            if lag[pp] > lo:
                v = A[i, j] * gdens(lag[pp], cpar[j], gpar[j])
                wbuf[m] = v; kind[m] = 2; who[m] = l; tot += v; tch += v; m += 1
            if cm_on and lag[pp] <= Wc and lag[pp] > 0.0 and lab[l] == 0 and nfol[l] < nmax:
                b = min(int(lag[pp] / hw), HB - 1)
                v = Rr[nfol[l]] * q[j, i] * h[b] / hw
                wbuf[m] = v; kind[m] = 1; who[m] = l; tot += v; m += 1
        if umode == 1:
            b0 = int(tk / BW)
            for b in range(max(b0 - 1, 0), min(b0 + 1, nb - 1) + 1):
                for r in range(bkn[b]):
                    e = bk[b, r]; d = tk - ev_t[e]
                    if d > 0.0 and d <= L_CUT and m < 4090:
                        v = Bu[i] * gdens(d, cu, gu)
                        wbuf[m] = v; kind[m] = 3; who[m] = e; tot += v; tch += v; m += 1
            v = muu * Bu[i] * new_weight(tk, T, S, cu, gu, exact_end)
            wbuf[m] = v; kind[m] = 4; who[m] = -1; tot += v; tch += v; m += 1
        elif umode == 2:
            v = kappa[i]
            wbuf[m] = v; kind[m] = 5; who[m] = -1; tot += v; tch += v; m += 1
        pchild[k] = tch / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += wbuf[r]
            if x <= acc:
                s = r; break
        kd = kind[s]
        if kd == 4:
            up = min(tk, L_CUT)
            if exact_end and T - tk < L_CUT:
                g0 = np.exp(-S * gcdf(T - tk, cu, gu))
                while True:                       # exact rejection draw of the new call's time
                    d = tl_draw(np.random.random(), up, cu, gu)
                    if np.random.random() * g0 <= np.exp(-S * gcdf(T - tk + d, cu, gu)):
                        break
            else:
                d = tl_draw(u2[k], up, cu, gu)
            e, nfree = ev_add(tk - d, ev_t, ev_n, ev_b, bk, bkn, free, nfree)
            ev_n[e] = 1; lab[k] = 3; par[k] = e
        else:
            lab[k] = kd; par[k] = who[s]
            if kd == 1:
                nfol[who[s]] += 1
            elif kd == 3:
                ev_n[who[s]] += 1
    return nfree


@njit(cache=False)
def move_events_grid(t, lab, par, ev_t, ev_n, ev_b, bk, bkn, alive, cu, gu, S, T, shift, upick):
    """Griddy Gibbs for every unrecorded call's time: candidate delays d_j before its first child at the
    quantiles (j + shift) / M of g_u restricted to the feasible range; weight = prod over the other children
    of g_u times the end-of-record factor (the first child's density is the grid's own measure)."""
    M = 200
    N = t.shape[0]; E = ev_t.shape[0]
    first = np.full(E, np.inf); last = np.full(E, -np.inf)
    cnt = np.zeros(E + 1, np.int64)
    for k in range(N):
        if lab[k] == 3:
            e = par[k]
            if t[k] < first[e]:
                first[e] = t[k]
            if t[k] > last[e]:
                last[e] = t[k]
            cnt[e + 1] += 1
    for e in range(E):
        cnt[e + 1] += cnt[e]
    fill = cnt[:-1].copy(); ch = np.zeros(cnt[E], np.int64)
    for k in range(N):
        if lab[k] == 3:
            ch[fill[par[k]]] = k; fill[par[k]] += 1
    lw = np.zeros(M); dd = np.zeros(M)
    for e in range(E):
        if not alive[e]:
            continue
        up = min(first[e], L_CUT - (last[e] - first[e]))
        mx = -1e300
        for j in range(M):
            d = tl_draw((j + shift[e]) / M, up, cu, gu)
            tau = first[e] - d
            v = -S * gcdf(T - tau, cu, gu)
            skipped = False
            for r in range(cnt[e], cnt[e + 1]):
                kk = ch[r]
                if t[kk] == first[e] and not skipped:     # one first child only (ties at the same ms)
                    skipped = True
                    continue
                v += np.log(gdens(t[kk] - tau, cu, gu))
            lw[j] = v; dd[j] = d
            if v > mx:
                mx = v
        tot = 0.0
        for j in range(M):
            lw[j] = np.exp(lw[j] - mx); tot += lw[j]
        x = upick[e] * tot; acc = 0.0; s = M - 1
        for j in range(M):
            acc += lw[j]
            if x <= acc:
                s = j; break
        tnew = first[e] - dd[s]
        nb = int(tnew / BW)
        if nb != ev_b[e]:
            ev_unlink(e, ev_b, bk, bkn)
            ev_b[e] = nb; bk[nb, bkn[nb]] = e; bkn[nb] += 1
        ev_t[e] = tnew


@njit(cache=False)
def kernel_obj_lo(x, lags_j, cb_j, lo):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for s in lags_j:
        v += np.log(max(gdens(s, cc, gg), 1e-300))
    M = 0.0
    G0 = gcdf(lo, cc, gg)
    for b in cb_j:
        M += max(gcdf(b, cc, gg) - G0, 0.0)
    return -(v - lags_j.shape[0] * np.log(max(M, 1e-300)))


@njit(cache=False)
def masses_lo(c, cb, cpar, gpar, lo):
    M = np.zeros(D)
    for l in range(c.shape[0]):
        j = c[l]
        M[j] += max(gcdf(cb[l], cpar[j], gpar[j]) - gcdf(lo, cpar[j], gpar[j]), 0.0)
    return M


@njit(cache=False)
def short_lag_mass(c, cb, cpar, gpar, lo, A):
    """Expected responses of each species at lags <= lo (censor2's fraction correction)."""
    out = np.zeros(D)
    for l in range(c.shape[0]):
        j = c[l]
        g = gcdf(min(lo, cb[l]), cpar[j], gpar[j])
        for i in range(D):
            out[i] += A[i, j] * g
    return out


def _ztp_S(m):
    if m <= 1.0 + 1e-9:
        return 1e-6
    S = max(2.0 * (m - 1.0), 1e-3)
    for _ in range(100):
        S = m * (1.0 - np.exp(-S))
    return S


def _gcdf_np(s, cc, gg):
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    s = np.clip(s, 0.0, L_CUT)
    return (1.0 - (1.0 + s / cc) ** (-gg)) / z


def _full_mstep(Ni, lu, tau_end, nplus, T, x0):
    """Maximise the augmented likelihood of the latent unrecorded calls over log(B), log(c_u), log(gamma_u)
    with mu_u profiled: mu = n+ / I, I = int_0^T (1 - exp(-S G(T - tau))) dtau."""
    xq = (np.arange(200) + 0.5) * (L_CUT / 200)

    def nll(x):
        B = np.exp(x[:3]); cc, gg = np.exp(x[3]), np.exp(x[4]); S = B.sum()
        I = (T - L_CUT) * (1.0 - np.exp(-S)) + np.sum(1.0 - np.exp(-S * _gcdf_np(xq, cc, gg))) * (L_CUT / 200)
        z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
        lg = np.log(gg / cc) - (1.0 + gg) * np.log1p(lu / cc) - np.log(z)
        ll = nplus * np.log(nplus / I) - nplus - S * _gcdf_np(tau_end, cc, gg).sum() + np.sum(Ni * x[:3]) + lg.sum()
        return -ll

    lo = [np.log(1e-3)] * 3 + [np.log(C_LO), np.log(G_LO)]
    hi = [np.log(20.0)] * 3 + [np.log(C_HI), np.log(G_HI)]
    res = minimize(nll, np.clip(x0, lo, hi), method="L-BFGS-B", bounds=list(zip(lo, hi)), options={"maxiter": 40})
    B = np.exp(res.x[:3]); cc, gg = np.exp(res.x[3]), np.exp(res.x[4]); S = B.sum()
    xq_I = (T - L_CUT) * (1.0 - np.exp(-S)) + np.sum(1.0 - np.exp(-S * _gcdf_np(xq, cc, gg))) * (L_CUT / 200)
    return B, nplus / xq_I, cc, gg, res.x


def fit(data_dir, level="mjp", unrec="latent", cm="exact", events="mh", umstep="ztp", exact_end=False,
        sweeps=400, seed=0, nmax=10, Wc=2.0, DT=60.0, Q=41, log_range=3.0):
    rng = np.random.default_rng(seed)
    seed_numba(seed + 12345)
    ev = pd.read_csv(f"{data_dir}/calls.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["species"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    N = len(t); T = t1 - t0
    nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % DAY) / 3600.0).astype(np.int64) % K
    hour_of = ((np.arange(nsteps) + 0.5) * DT / 3600.0).astype(np.int64)
    nhours = int(hour_of.max()) + 1
    cb = T - t
    kptr, pl, lag = R.make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    lo = 2.0 if cm == "censor2" else 0.0
    cm_on = cm in ("exact", "poisson")
    umode = {"latent": 1, "meanfield": 2}.get(unrec, 0)
    A = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    pcount = np.r_[0.8, np.full(nmax, 0.2 / nmax)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.5 * n / T)[:, None], K, 1)
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    sig_z = 0.5; p_z = 0.1
    logL = np.linspace(-log_range, log_range, Q); Lq = np.exp(logL)
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    Lidx = np.zeros((D, nsteps), np.int64); Zidx = np.full((1, nsteps), Q // 2, np.int64)
    Lval = np.ones((D, nsteps)); Zval = np.ones(nsteps); Lh = np.ones((D, nhours))
    Lk = [np.exp(np.linspace(-1.5, 1.5, KS)) for _ in range(D)]
    Pm = [np.full((KS, KS), 0.02 / (KS - 1)) + np.eye(KS) * (0.98 - 0.02 / (KS - 1)) for _ in range(D)]
    pi0 = [np.full(KS, 1.0 / KS) for _ in range(D)]
    pchild = np.zeros(N)
    Bu = np.full(D, 0.3 if umode == 1 else 0.0); muu = 0.1 * n.sum() / T; cu, gu = 6.0, 0.6
    kappa = 0.1 * n / T
    xfull = np.r_[np.log(np.full(3, 0.3)), np.log(6.0), np.log(0.6)]
    nbk = int(T / BW) + 2
    ECAP = N + 16
    bc = np.bincount((t / BW).astype(np.int64), minlength=nbk)
    BCAP = int((bc[:-1] + bc[1:]).max()) + 2
    ev_t = np.zeros(ECAP); ev_n = np.zeros(ECAP, np.int64); ev_b = np.zeros(ECAP, np.int64)
    bk = np.zeros((nbk, BCAP), np.int64); bkn = np.zeros(nbk, np.int64)
    free = np.arange(ECAP - 1, -1, -1).astype(np.int64); nfree = ECAP
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); accB = np.zeros(D); accU = np.zeros(3); nacc = 0
    hw = Wc / HB
    Lmap = (np.arange(D)[:, None] * nsteps + np.arange(nsteps)[None, :]).astype(np.int64)
    expo_base = np.stack([phi[i, sbin] * DT for i in range(D)])
    for sw in range(sweeps):
        bg = lab == 0
        cnt = np.zeros((D, nsteps)); np.add.at(cnt, (c[bg], step[bg]), 1.0)
        expo_base = np.stack([phi[i, sbin] * DT for i in range(D)])
        if unrec == "sharedlevel":
            prz = np.exp(-0.5 * (logL / sig_z) ** 2); prz /= prz.sum()
            ez = (expo_base * Lval / Zval[None, :]).sum(0)[None, :]
            jz, s2z, ndz = ffbs_gen(cnt.sum(0)[None, :], ez, Lq, prz, p_z, rng.uniform(size=(1, nsteps)),
                                    rng.uniform(size=(1, nsteps)), Zidx)
            Zval = Lq[Zidx[0]]
            sig_z = float(np.sqrt(s2z / ndz)); p_z = min(max(jz / (nsteps - 1), 1e-6), 0.5)
        if level == "mjp":
            pri = np.exp(-0.5 * (logL / sigma) ** 2); pri /= pri.sum()
            jumps, ss2, ndraw = ffbs_gen(cnt, expo_base * Zval[None, :], Lq, pri, p, rng.uniform(size=(D, nsteps)),
                                         rng.uniform(size=(D, nsteps)), Lidx)
            sigma = float(np.sqrt(ss2 / ndraw)); p = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
            Lsp = Lq[Lidx]
        elif level == "mmpp":
            Lsp = np.empty((D, nsteps))
            for i in range(D):
                EL, Lk[i], Pm[i], pi0[i] = baum_welch(cnt[i], expo_base[i] * Zval, Lk[i], Pm[i], pi0[i],
                                                      rng.uniform(size=nsteps))
                Lsp[i] = EL
        elif level == "hour":
            Lsp = Lh[:, hour_of]
        else:
            Lsp = np.ones((D, nsteps))
        Lval = Lsp * Zval[None, :]
        nfree = gibbs_e(t, c, step, binidx, kptr, pl, lag, Lval, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol,
                        rng.uniform(size=N), rng.uniform(size=N), pchild, T, Bu, muu, cu, gu,
                        ev_t, ev_n, ev_b, bk, bkn, free, nfree, umode, kappa, lo, cm_on, Wc, nmax, exact_end)
        alive = ev_n > 0
        if umode == 1:
            if events == "grid":
                move_events_grid(t, lab, par, ev_t, ev_n, ev_b, bk, bkn, alive, cu, gu, Bu.sum(), T,
                                 rng.uniform(size=ECAP), rng.uniform(size=ECAP))
            else:
                R.move_events(t, lab, par, ev_t, ev_n, ev_b, bk, bkn, alive, cu, gu, Bu.sum(), T,
                              rng.uniform(size=ECAP), rng.uniform(size=ECAP))
            if lo == 0.0:
                # the reference's split / merge moves (exogenous call + some of its responses <-> unrecorded call
                # with those children); the level enters through a flat value array and an index map. Not used
                # with censor2, whose responses may not lie within 2 s (a merge would create such responses).
                nfree, _, _ = R.block_moves(t, c, step, binidx, np.ascontiguousarray(Lval).ravel(), Lmap, phi, A,
                                            cpar, gpar, pcount, lab, par, nfol, T, Bu, muu, cu, gu, ev_t, ev_n, ev_b,
                                            bk, bkn, free, nfree, rng.permutation(N), rng.uniform(size=(N, 64)),
                                            rng.uniform(size=N), rng.uniform(size=N))
            alive = ev_n > 0
        # ---- M-step
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lval[i] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        if level == "hour":
            cnt = np.zeros((D, nsteps)); np.add.at(cnt, (c[bg], step[bg]), 1.0)
            for i in range(D):
                e_i = phi[i, sbin] * DT * Zval
                nh = np.bincount(hour_of, weights=cnt[i], minlength=nhours)
                eh = np.bincount(hour_of, weights=e_i, minlength=nhours)
                Lh[i] = (nh + 1.0) / (eh + 1.0)
                Lh[i] /= Lh[i].mean()
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() < 5:
                continue
            res = minimize(kernel_obj_lo, np.log([cpar[j], gpar[j]]), args=(lagc[sel], cb[c == j], lo),
                           method="L-BFGS-B", bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],
                           options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        Mj = masses_lo(c, cb, cpar, gpar, lo)
        cnt2 = np.zeros((D, D)); np.add.at(cnt2, (c[ch], c[pc]), 1.0)
        A = cnt2 / np.maximum(Mj[None, :], 1e-12)
        if umode == 1:
            uc = lab == 3
            nplus = int(alive.sum())
            Ni = np.bincount(c[uc], minlength=D).astype(float)
            if nplus > 0:
                lu = t[uc] - ev_t[par[uc]]
                if umstep == "full" and len(lu) >= 5:
                    Bu, muu, cu, gu, xfull = _full_mstep(Ni, lu, T - ev_t[alive], nplus, T, xfull)
                else:
                    S = _ztp_S(Ni.sum() / nplus)
                    Bu = Ni * (1.0 - np.exp(-S)) / nplus
                    muu = nplus / (T * (1.0 - np.exp(-S)))
                    if len(lu) >= 5:
                        res = minimize(R.kernel_obj, np.log([cu, gu]), args=(lu, T - ev_t[alive]), method="L-BFGS-B",
                                       bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],
                                       options={"maxiter": 30})
                        cu, gu = np.exp(res.x)
        elif umode == 2:
            kappa = np.bincount(c[lab == 5], minlength=D) / T + 1e-9
        fo = lab == 1; pf = par[fo]
        if cm_on:
            hist = np.bincount(nfol[bg], minlength=nmax + 1)[:nmax + 1].astype(float) + 0.5
            if cm == "poisson":
                from scipy.stats import poisson
                nu = fo.sum() / max(bg.sum(), 1)
                pcount = poisson.pmf(np.arange(nmax + 1), nu); pcount /= pcount.sum()
                pcount = np.maximum(pcount, 1e-300)
            else:
                pcount = hist / hist.sum()
            qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
            q = qc / qc.sum(1, keepdims=True)
            hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
            h = hb / hb.sum()
        if sw >= burn:
            fs = np.bincount(c, weights=pchild, minlength=D)
            if lo > 0:
                fs = fs + short_lag_mass(c, cb, cpar, gpar, lo, A)
            accA += A; accF += fs / n; accB += Bu
            accU += [muu, cu, gu]; nacc += 1
    A = accA / nacc
    f = np.clip(accF / nacc, 0.0, 1.0)
    return dict(A=A.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=f.round(4).tolist(),
                B=(accB / nacc).round(4).tolist(), mu_u=float(accU[0] / nacc), c_u=float(accU[1] / nacc),
                g_u=float(accU[2] / nacc), c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(),
                pcount=pcount.round(3).tolist(), kappa=np.asarray(kappa).tolist(),
                un_share=float(np.isin(lab, (3, 5)).mean()), n_events=int((ev_n > 0).sum()))


def emit(est):
    """Add the task's output keys to a fit dict."""
    A = np.where(np.asarray(est["A"]) < 1e-4, 0.0, np.asarray(est["A"], float))
    est["response_matrix"] = [[float(x) for x in row] for row in A.round(6)]
    est["response_fraction"] = [float(x) for x in np.clip(np.asarray(est["f"], float), 0, 1).round(6)]
    return est


def finish(est, data_dir, out, t_start):
    """Write est (+ errors against DATA_DIR/truth.json if present) to out, as the reference's dev CLI."""
    est = emit(est)
    est["seconds"] = round(time.time() - t_start, 1)
    try:
        tr = json.load(open(f"{data_dir}/truth.json"))
        A0 = np.asarray(tr["response_matrix"]); A1 = np.asarray(est["response_matrix"])
        rho1 = float(max(abs(np.linalg.eigvals(A1))))
        un = tr["unrecorded"] if "unrecorded" in tr else tr["spec"]["un"]
        est["err"] = dict(maxA=float(np.abs(A1 - A0).max()), drho=rho1 - tr["spectral_radius"],
                          df=(np.asarray(est["response_fraction"]) - tr["response_fraction"]).round(4).tolist())
        if "B" in est:
            est["err"]["dB"] = (np.asarray(est["B"]) - un["B"]).round(4).tolist()
    except FileNotFoundError:
        pass
    with open(out, "w") as fh:
        json.dump(est, fh, indent=1)
    print(data_dir, json.dumps(est.get("err")), est["seconds"], "s")
