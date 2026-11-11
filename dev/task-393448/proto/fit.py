"""Prototype estimator (stochastic EM over every call's latent role) with control modes.

modes: full (reference), plain (no alarm class, no silence), nosil (alarm class from marks only, psi = 1),
       thr:X (alarm = peak >= X kHz, fixed, silence after them), exoonly (silence on spontaneous calls only),
       nolevel (no activity level)
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

S = 3
KW = 60.0
LAT = 0.3
KMAX = KW + LAT
SPAN = 480.0
DAY = 86400.0
STEP = 60.0
CELL = 2.0
NPB = 96
NLV = 31
LOGW = 2.5
MK0, MKW, NMK = 1.5, 0.1, 77
REG_HI, AL_LO = 8.6, 6.8
C_LO, C_HI, G_LO, G_HI = 0.5, 4.0, 1.0, 2.0
PSI_E = np.array([0., 5., 10., 20., 30., 45., 60., 90., 120., 150., 180., 210., 240., 300., 360., 420., 480.])
LAG_E = np.array([0., .1, .2, .3, .45, .6, .8, 1., 1.3, 1.7, 2.2, 3., 4., 5.5, 7.5, 10., 14., 20., 28., 40., 60.])


@njit(cache=False)
def find_bin(u, e):
    lo = 0; hi = e.shape[0] - 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if u >= e[m]:
            lo = m
        else:
            hi = m
    return lo


@njit(cache=False)
def kdens(s, c, g):
    x = s - LAT
    if x < 0.0 or x > KW:
        return 0.0
    z = 1.0 - (1.0 + KW / c) ** (-g)
    return (g / c) * (1.0 + x / c) ** (-(1.0 + g)) / z


@njit(cache=False)
def kcdf(s, c, g):
    x = s - LAT
    if x <= 0.0:
        return 0.0
    if x >= KW:
        return 1.0
    z = 1.0 - (1.0 + KW / c) ** (-g)
    return (1.0 - (1.0 + x / c) ** (-g)) / z


@njit(cache=False)
def parents_index(t):
    n = t.shape[0]
    start = np.zeros(n + 1, np.int64)
    p = 0
    for k in range(n):
        while t[k] - t[p] > KMAX:
            p += 1
        start[k + 1] = start[k] + (k - p)
    who = np.zeros(start[n], np.int64); lag = np.zeros(start[n])
    p = 0; q = 0
    for k in range(n):
        while t[k] - t[p] > KMAX:
            p += 1
        for l in range(p, k):
            who[q] = l; lag[q] = t[k] - t[l]; q += 1
    return start, who, lag


@njit(cache=False)
def prev_alarm(k, t, isal):
    m = k - 1
    while m >= 0 and t[k] - t[m] < SPAN:
        if isal[m]:
            return m
        m -= 1
    return -1


@njit(cache=False)
def next_alarm_time(k, t, isal):
    n = t.shape[0]
    m = k + 1
    while m < n and t[m] - t[k] < SPAN:
        if isal[m] and t[m] > t[k]:
            return t[m]
        m += 1
    return t[k] + SPAN


@njit(cache=False)
def set_region(t, k, hi, src, lpsi, lphiC, lphiG, ng):
    """Silence after t[k] up to time hi is governed by the alarm at time src (src < 0: none)."""
    n = t.shape[0]
    m = k + 1
    while m < n and t[m] < hi:
        if t[m] > t[k]:
            if src >= 0.0 and t[m] - src < SPAN:
                lphiC[m] = lpsi[find_bin(t[m] - src, PSI_E)]
            else:
                lphiC[m] = 0.0
        m += 1
    g = int(t[k] / CELL)
    while g < ng:
        x = (g + 0.5) * CELL
        if x >= hi:
            break
        if x > t[k]:
            if src >= 0.0 and x - src < SPAN:
                lphiG[g] = lpsi[find_bin(x - src, PSI_E)]
            else:
                lphiG[g] = 0.0
        g += 1


@njit(cache=False)
def all_phi(t, isal, lpsi, ng):
    n = t.shape[0]
    lphiC = np.zeros(n); lphiG = np.zeros(ng)
    last = -1.0
    for m in range(n):
        if last >= 0.0 and t[m] - last < SPAN and t[m] > last:
            lphiC[m] = lpsi[find_bin(t[m] - last, PSI_E)]
        if isal[m]:
            last = t[m]
    # grid
    k = 0; last = -1.0
    for g in range(ng):
        x = (g + 0.5) * CELL
        while k < n and t[k] < x:
            if isal[k]:
                last = t[k]
            k += 1
        if last >= 0.0 and x - last < SPAN:
            lphiG[g] = lpsi[find_bin(x - last, PSI_E)]
    return lphiC, lphiG


@njit(cache=False)
def response_grid(t, sp, active, A, cpar, gpar, ng):
    """Unsilenced response intensity (all species summed) on the cell grid, from the active parents."""
    nk = int(KMAX / CELL) + 2
    tab = np.zeros((S, nk))
    for j in range(S):
        a = 0.0
        for i in range(S):
            a += A[i, j]
        prev = 0.0
        for q in range(nk):
            hi = kcdf(min((q + 0.5) * CELL, KMAX), cpar[j], gpar[j])
            tab[j, q] = a * (hi - prev) / CELL
            prev = hi
    out = np.zeros(ng)
    for l in range(t.shape[0]):
        if not active[l]:
            continue
        j = sp[l]
        g0 = int(t[l] / CELL)
        for q in range(nk):
            g = g0 + q
            if g >= ng:
                break
            out[g] += tab[j, q]
    return out, tab


@njit(cache=False)
def sweep(t, sp, mbin, canreg, canal, start, who, lag, lab, par, nch, isal, lpsi, lphiC, lphiG, lam, tab, wasact,
          base, A, cpar, gpar, Freg, Gal, ra, u, pal, pre, ng, mode):
    n = t.shape[0]
    wb = np.zeros(4096); kd = np.zeros(4096, np.int64); wh = np.zeros(4096, np.int64)
    nk = tab.shape[1]
    for k in range(n):
        i = sp[k]
        if lab[k] == 2:
            nch[par[k]] -= 1
        if lab[k] == 1 and mode != 2:
            isal[k] = False
            nxt = next_alarm_time(k, t, isal)
            pa = prev_alarm(k, t, isal)
            set_region(t, k, nxt, t[pa] if pa >= 0 else -1.0, lpsi, lphiC, lphiG, ng)
        fixed_alarm = mode == 2 and lab[k] == 1
        if fixed_alarm:
            pal[k] = 1.0; pre[k] = 0.0
            continue
        Pk = np.exp(lphiC[k]) if mode != 5 else 1.0
        fr = Freg[i, mbin[k]] if canreg[k] else 0.0
        m = 0
        wb[m] = base[k] * np.exp(lphiC[k]) * fr; kd[m] = 0; wh[m] = -1; tot = wb[m]; m += 1
        tr = 0.0
        for q in range(start[k], start[k + 1]):
            if m >= 4090:
                break
            l = who[q]
            if isal[l]:
                continue
            v = A[i, sp[l]] * kdens(lag[q], cpar[sp[l]], gpar[sp[l]]) * Pk * fr
            wb[m] = v; kd[m] = 2; wh[m] = l; tot += v; tr += v; m += 1
        va = 0.0
        if mode != 2 and mode != 4 and nch[k] == 0 and canal[k]:
            # likelihood change of making k an alarm: silence reset on (t_k, next alarm), k loses offspring
            nxt = next_alarm_time(k, t, isal)
            pa = prev_alarm(k, t, isal)
            src = t[pa] if pa >= 0 else -1.0
            d = 0.0
            if mode != 5:
                mm = k + 1
                while mm < n and t[mm] < nxt:
                    if t[mm] > t[k] and not isal[mm]:
                        newl = lpsi[find_bin(t[mm] - t[k], PSI_E)] if t[mm] - t[k] < SPAN else 0.0
                        d += newl - lphiC[mm]
                    mm += 1
                g = int(t[k] / CELL)
                g0 = g
                integ = 0.0
                while g < ng:
                    x = (g + 0.5) * CELL
                    if x >= nxt:
                        break
                    if x > t[k]:
                        newv = np.exp(lpsi[find_bin(x - t[k], PSI_E)]) if x - t[k] < SPAN else 1.0
                        lm = lam[g]
                        if wasact[k]:
                            q = g - g0
                            if q < nk:
                                lm -= tab[sp[k], q]
                        integ += lm * (newv - np.exp(lphiG[g]))
                    g += 1
                d -= integ * CELL
            else:
                # exoonly: silence acts on spontaneous calls only
                mm = k + 1
                while mm < n and t[mm] < nxt:
                    if t[mm] > t[k] and lab[mm] == 0:
                        newl = lpsi[find_bin(t[mm] - t[k], PSI_E)] if t[mm] - t[k] < SPAN else 0.0
                        d += newl - lphiC[mm]
                    mm += 1
                g = int(t[k] / CELL)
                integ = 0.0
                while g < ng:
                    x = (g + 0.5) * CELL
                    if x >= nxt:
                        break
                    if x > t[k]:
                        newv = np.exp(lpsi[find_bin(x - t[k], PSI_E)]) if x - t[k] < SPAN else 1.0
                        integ += lam[g] * (newv - np.exp(lphiG[g]))
                    g += 1
                d -= integ * CELL
            # offspring exposure of k under the current silence
            ex = 0.0
            g = int(t[k] / CELL)
            for q in range(nk):
                if g + q >= ng:
                    break
                ex += tab[sp[k], q] * CELL * np.exp(lphiG[g + q])
            if mode == 5:
                ex = 0.0
                g = int(t[k] / CELL)
                for q in range(nk):
                    if g + q >= ng:
                        break
                    ex += tab[sp[k], q] * CELL
            va = ra[i, k] * Gal[mbin[k]] * np.exp(min(d + ex, 60.0))
            wb[m] = va; kd[m] = 1; wh[m] = -1; tot += va; m += 1
        pal[k] = va / tot; pre[k] = tr / tot
        x = u[k] * tot; acc = 0.0; ch = m - 1
        for r in range(m):
            acc += wb[r]
            if x <= acc:
                ch = r
                break
        lab[k] = kd[ch]; par[k] = wh[ch]
        if kd[ch] == 2:
            nch[wh[ch]] += 1
        if kd[ch] == 1:
            isal[k] = True
            nxt = next_alarm_time(k, t, isal)
            set_region(t, k, nxt, t[k], lpsi, lphiC, lphiG, ng)


@njit(cache=False)
def ffbs(sp, stp, isbg, prof, pbs, nst, expo, lv, pri, p, u1, u2, idx):
    nq = lv.shape[0]
    ll = np.log(lv)
    cnt = np.zeros((S, nst))
    for k in range(sp.shape[0]):
        if isbg[k]:
            cnt[sp[k], stp[k]] += 1.0
    jumps = 0.0; s2 = 0.0; nd = 0.0
    f = np.zeros((nst, nq))
    for i in range(S):
        for s in range(nst):
            e = prof[i, pbs[s]] * expo[s]
            mx = -1e300
            for q in range(nq):
                v = cnt[i, s] * ll[q] - lv[q] * e
                f[s, q] = v
                if v > mx:
                    mx = v
            for q in range(nq):
                f[s, q] = np.exp(f[s, q] - mx)
        z = 0.0
        for q in range(nq):
            f[0, q] *= pri[q]; z += f[0, q]
        for q in range(nq):
            f[0, q] /= z
        for s in range(1, nst):
            z = 0.0
            for q in range(nq):
                f[s, q] *= (1.0 - p) * f[s - 1, q] + p * pri[q]; z += f[s, q]
            for q in range(nq):
                f[s, q] /= z
        acc = 0.0; cur = nq - 1
        for q in range(nq):
            acc += f[nst - 1, q]
            if u2[i, nst - 1] <= acc:
                cur = q
                break
        idx[i, nst - 1] = cur
        for s in range(nst - 2, -1, -1):
            stay = (1.0 - p) * f[s, cur]; jmp = p * pri[cur]
            if u1[i, s] < jmp / (jmp + stay):
                jumps += 1.0; s2 += ll[cur] ** 2; nd += 1.0
                acc = 0.0; nw = nq - 1
                for q in range(nq):
                    acc += f[s, q]
                    if u2[i, s] <= acc:
                        nw = q
                        break
                cur = nw
            idx[i, s] = cur
        s2 += ll[idx[i, 0]] ** 2; nd += 1.0
    return jumps, s2, nd


def isotonic_up(y, w):
    blocks = []
    for a, b in zip(y, w):
        blocks.append([a, b, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            a2, b2, n2 = blocks.pop(); a1, b1, n1 = blocks.pop()
            blocks.append([(a1 * b1 + a2 * b2) / max(b1 + b2, 1e-300), b1 + b2, n1 + n2])
    return np.concatenate([[a] * n for a, _, n in blocks])


def kernel_nll(x, lags, wexp):
    c, g = np.exp(x)
    z = 1.0 - (1.0 + KW / c) ** (-g)
    y = np.maximum(lags - LAT, 0.0)
    ll = np.sum(np.log(np.maximum((g / c) * (1.0 + y / c) ** (-(1.0 + g)) / z, 1e-300)))
    cdf = (1.0 - (1.0 + LAG_E / c) ** (-g)) / z
    return -(ll - len(lags) * np.log(max(float(np.sum(wexp * np.diff(cdf))), 1e-300)))


def lag_exposure(t, sp, act, alarm_t, lpsi, T, mode_sil=True):
    mids = LAT + 0.5 * (LAG_E[1:] + LAG_E[:-1])
    W = np.zeros((S, len(mids)))
    tl = t[act]; sl = sp[act]
    for b, mid in enumerate(mids):
        x = tl + mid
        ok = x < T
        if mode_sil and len(alarm_t):
            k = np.searchsorted(alarm_t, x, side="left") - 1
            u = x - alarm_t[np.maximum(k, 0)]
            inside = (k >= 0) & (u < SPAN) & (u > 0)
            bins = np.clip(np.searchsorted(PSI_E, np.where(inside, u, 0.0), side="right") - 1, 0, len(PSI_E) - 2)
            ph = np.where(inside, np.exp(lpsi[bins]), 1.0)
        else:
            ph = np.ones(len(x))
        W[:, b] = np.bincount(sl[ok], weights=ph[ok], minlength=S)
    return W


def fit(data_dir, mode="full", sweeps=300, seed=0, init=7.4):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/calls.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; sp = ev["species"].to_numpy(np.int64); mk = ev["peak_khz"].to_numpy(float)
    o = np.lexsort((sp, t)); t, sp, mk = t[o], sp[o], mk[o]
    n = len(t); T = t1 - t0
    nst = int(T / STEP); per = int(round(STEP / CELL)); ng = nst * per
    stp = np.minimum((t / STEP).astype(np.int64), nst - 1)
    hb = (((t + t0) % DAY) / DAY * NPB).astype(np.int64) % NPB
    pbs = (((((np.arange(nst) + 0.5) * STEP) + t0) % DAY) / DAY * NPB).astype(np.int64) % NPB
    cstep = np.arange(ng) // per
    mbin = np.clip(np.ceil((mk - MK0) / MKW - 1e-6).astype(np.int64) - 1, 0, NMK - 1)
    reg_ok = mk <= REG_HI + 0.005
    al_ok = mk >= AL_LO - 0.005
    if mode == "plain":
        reg_ok = np.ones(len(mk), bool)
    start, who, lag = parents_index(t)
    mcode = {"full": 0, "plain": 4, "nosil": 0, "exoonly": 5, "nolevel": 0}.get(mode.split(":")[0], 0)
    if mode.startswith("thr"):
        mcode = 2
    if mode == "plain":
        mcode = 4
    nn = np.bincount(sp, minlength=S).astype(float)
    A = np.full((S, S), 0.1); cpar = np.full(S, 1.5); gpar = np.full(S, 1.4)
    prof = np.repeat((0.6 * nn / T * 2.5)[:, None], NPB, 1)
    sig = 0.5; p = 1.0 - np.exp(-STEP / 1800.0)
    lv = np.exp(np.linspace(-LOGW, LOGW, NLV))
    idx = np.full((S, nst), NLV // 2, np.int64)
    if mode == "nolevel":
        lv = np.array([1.0]); idx = np.zeros((S, nst), np.int64)
    use_sil = mode not in ("plain", "nosil")
    lpsi = np.full(len(PSI_E) - 1, np.log(0.5 if use_sil else 1.0))
    lab = np.zeros(n, np.int64); par = np.full(n, -1, np.int64); nch = np.zeros(n, np.int64)
    if mode.startswith("thr"):
        thr = float(mode.split(":")[1])
        isal = (mk >= thr) & al_ok
        isal |= ~reg_ok
    elif mode == "plain":
        isal = np.zeros(n, bool)
    else:
        isal = ((mk >= init) & al_ok) | ~reg_ok
    lab[isal] = 1
    Freg = np.zeros((S, NMK)); Gal = np.zeros(NMK)
    def mark_update():
        nonlocal Freg, Gal
        for i in range(S):
            sel = (sp == i) & (lab != 1)
            h = np.bincount(mbin[sel], minlength=NMK).astype(float)
            sup = (MK0 + np.arange(NMK) * MKW) < REG_HI - 1e-9
            h = (h + 0.3) * sup
            Freg[i] = h / h.sum() / MKW
        if mode == "plain":
            Gal = np.zeros(NMK); return
        h = np.bincount(mbin[lab == 1], minlength=NMK).astype(float)
        sup = (MK0 + (np.arange(NMK) + 1) * MKW) > AL_LO - 1e-9
        h = (h + 0.3) * sup
        Gal = h / h.sum() / MKW
    mark_update()
    if mode == "plain":
        Freg[:] = 1.0
    lphiC, lphiG = all_phi(t, isal, lpsi, ng)
    burn = sweeps // 2
    accA = np.zeros((S, S)); accF = np.zeros(S); accL = np.zeros(S); accP = np.zeros(len(PSI_E) - 1); na = 0
    tm = time.time()
    for it in range(sweeps):
        expo = np.exp(lphiG if mode != "nolevel" or True else 0 * lphiG).reshape(nst, per).sum(1) * CELL
        if mode in ("plain", "nosil"):
            expo = np.full(nst, STEP)
        pri = np.exp(-0.5 * (np.log(lv) / sig) ** 2); pri /= pri.sum()
        if mode != "nolevel":
            jumps, s2, nd = ffbs(sp, stp, lab == 0, prof, pbs, nst, expo, lv, pri, p,
                                 rng.uniform(size=(S, nst)), rng.uniform(size=(S, nst)), idx)
            sig = float(np.sqrt(s2 / nd)); p = min(max(jumps / ((nst - 1) * S), 1e-6), 0.5)
        # spontaneous profile
        bg = lab == 0
        num = np.zeros((S, NPB)); np.add.at(num, (sp[bg], hb[bg]), 1.0)
        den = np.zeros((S, NPB))
        for i in range(S):
            np.add.at(den[i], pbs, lv[idx[i]] * expo)
        prof = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        base = lv[idx[sp, stp]] * prof[sp, hb]
        # alarm rate per species and profile bin (alarms are not silenced and have no level)
        al = lab == 1
        tb = np.bincount(pbs, minlength=NPB) * STEP
        ra_b = np.zeros((S, NPB)); np.add.at(ra_b, (sp[al], hb[al]), 1.0)
        rab = (ra_b + 0.02) / tb[None, :]
        ra = np.zeros((S, n)); ra[:, :] = rab[:, hb]
        active = lab != 1
        lam, tab = response_grid(t, sp, active, A, cpar, gpar, ng)
        if mode == "exoonly":
            lam = np.zeros(ng)
        for i in range(S):
            lam += lv[idx[i, cstep]] * prof[i, pbs[cstep]]
        pal = np.zeros(n); pre = np.zeros(n)
        mc = mcode
        if mode == "plain":
            mc = 4
        sweep(t, sp, mbin, reg_ok, al_ok, start, who, lag, lab, par, nch, isal, lpsi, lphiC, lphiG, lam, tab, active.copy(),
              base, A, cpar, gpar, Freg, Gal, ra, rng.uniform(size=n), pal, pre, ng, mc)
        if not mode.startswith("thr") and mode != "plain":
            mark_update()
        # silence step function: direct MLE per bin given the unsilenced intensity, then isotonic
        if use_sil:
            act = lab != 1
            lam2, _ = response_grid(t, sp, act, A, cpar, gpar, ng)
            for i in range(S):
                lam2 += lv[idx[i, cstep]] * prof[i, pbs[cstep]]
            at = t[lab == 1]
            gx = (np.arange(ng) + 0.5) * CELL
            kk = np.searchsorted(at, gx, side="left") - 1
            uu = gx - at[np.maximum(kk, 0)]
            ins = (kk >= 0) & (uu < SPAN)
            gb = np.searchsorted(PSI_E, uu[ins], side="right") - 1
            if mode == "exoonly":
                lamx = np.zeros(ng)
                for i in range(S):
                    lamx += lv[idx[i, cstep]] * prof[i, pbs[cstep]]
                den_b = np.bincount(gb, weights=lamx[ins], minlength=len(PSI_E) - 1) * CELL
                cc = (lab == 0)
            else:
                den_b = np.bincount(gb, weights=lam2[ins], minlength=len(PSI_E) - 1) * CELL
                cc = act
            kc = np.searchsorted(at, t, side="left") - 1
            uc = t - at[np.maximum(kc, 0)]
            insc = (kc >= 0) & (uc < SPAN) & (uc > 0) & cc
            cb = np.searchsorted(PSI_E, uc[insc], side="right") - 1
            num_b = np.bincount(cb, minlength=len(PSI_E) - 1).astype(float)
            ps = (num_b + 0.5) / (den_b + 0.5)
            ps = np.minimum(isotonic_up(np.minimum(ps, 1.0), den_b + 1e-9), 1.0)
            lpsi = np.log(np.maximum(ps, 1e-3))
            lphiC, lphiG = all_phi(t, lab == 1, lpsi, ng)
            isal = lab == 1
        # responses: kernel and A with the silenced exposure
        act = lab != 1
        at = t[lab == 1]
        W = lag_exposure(t, sp, act, at, lpsi, T, mode_sil=use_sil and mode != "exoonly")
        ch = lab == 2
        pc = par[ch]; lg = t[ch] - t[pc]
        for j in range(S):
            sel = sp[pc] == j
            if sel.sum() < 5:
                continue
            r = minimize(kernel_nll, np.log([cpar[j], gpar[j]]), args=(lg[sel], W[j]), method="L-BFGS-B",
                         bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))], options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(r.x)
        M = np.array([np.sum(W[j] * np.diff((1.0 - (1.0 + LAG_E / cpar[j]) ** (-gpar[j])) /
                                          (1.0 - (1.0 + KW / cpar[j]) ** (-gpar[j])))) for j in range(S)])
        cnt = np.zeros((S, S)); np.add.at(cnt, (sp[ch], sp[pc]), 1.0)
        A = cnt / np.maximum(M[None, :], 1e-12)
        if it >= burn:
            accA += A; accF += np.bincount(sp, weights=pre, minlength=S) / nn
            accL += np.bincount(sp, weights=pal, minlength=S) / nn
            accP += np.exp(lpsi); na += 1
        if it % 50 == 0:
            print(it, round(time.time() - tm, 1), np.round(A, 3).tolist(), int((lab == 1).sum()),
                  np.round(np.exp(lpsi), 2).tolist(), flush=True)
    A = accA / na
    return dict(A=A.tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=(accF / na).tolist(),
                a=(accL / na).tolist(), psi=(accP / na).round(3).tolist(), c=cpar.tolist(), g=gpar.tolist(),
                nal=int((lab == 1).sum()), secs=round(time.time() - tm, 1))


if __name__ == "__main__":
    d, mode, out = sys.argv[1], sys.argv[2], sys.argv[3]
    sw = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    init = float(sys.argv[5]) if len(sys.argv) > 5 else 7.4
    r = fit(d, mode, sw, init=init)
    tr = json.load(open(f"{d}/truth.json"))
    A0 = np.asarray(tr["response_matrix"])
    r["dA"] = float(np.abs(np.asarray(r["A"]) - A0).max())
    r["drho"] = r["rho"] - tr["spectral_radius"]
    r["df"] = float(np.abs(np.asarray(r["f"]) - tr["response_fraction"]).max())
    r["da"] = float(np.abs(np.asarray(r["a"]) - tr["alarm_fraction"]).max())
    r["data"] = d; r["mode"] = mode
    print("RESULT", d, mode, "dA %.4f drho %+.4f df %.4f da %.4f" % (r["dA"], r["drho"], r["df"], r["da"]), r["secs"])
    json.dump(r, open(out, "w"), indent=1)
