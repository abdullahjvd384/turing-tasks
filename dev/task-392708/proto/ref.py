"""Kill-fast prototype estimator for #392708 (impact-weighted reflexivity).

Stochastic EM over the latent role of every trade (exogenous primary / later trade of an earlier primary within
2 s / evoked primary of an earlier trade within 600 s). A trade's reactivity w is its marginal impact in its
decision, w = (S + v)^alpha - S^alpha with S the value of the decision's earlier trades; the decision a trade
joins changes the reactivity of every later trade of that decision (non-local update, done exactly).

modes: ref (above), pertrade (w = v^alpha, own value), novol (w = 1), twostage (novol fit, then alpha and B
re-estimated once from its labels).

usage: python ref.py DATA_DIR OUT.json [--mode ref] [--sweeps 300] [--seed 0]
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize, minimize_scalar

D = 3
SUPPORT = 600.0
WIN = 2.0
NB_H = 8
NFMAX = 15
GRID = 41
STEP = 60.0
DAY = 86400.0
NPROF = 24
AL_LO, AL_HI = 0.0, 1.0


@njit(cache=False)
def lomax_pdf(s, c, g):
    return (g / c) * (1.0 + s / c) ** (-(1.0 + g)) / (1.0 - (1.0 + SUPPORT / c) ** (-g))


@njit(cache=False)
def lomax_cdf(s, c, g):
    if s >= SUPPORT:
        return 1.0
    return (1.0 - (1.0 + s / c) ** (-g)) / (1.0 - (1.0 + SUPPORT / c) ** (-g))


@njit(cache=False)
def candidate_lists(t):
    n = t.shape[0]
    start = np.zeros(n + 1, np.int64)
    lo = 0
    for k in range(n):
        while t[k] - t[lo] > SUPPORT:
            lo += 1
        start[k + 1] = start[k] + k - lo
    src = np.empty(start[n], np.int64)
    gap = np.empty(start[n])
    lo = 0
    for k in range(n):
        while t[k] - t[lo] > SUPPORT:
            lo += 1
        b = start[k]
        for l in range(lo, k):
            src[b + l - lo] = l
            gap[b + l - lo] = t[k] - t[l]
    return start, src, gap


@njit(cache=False)
def sample_levels(n_exo, prof_step, lev, prior, pj, unif, out):
    """Markov jump level on a log grid per instrument; n_exo[i, s] exogenous primaries in step s,
    prof_step[i, s] = profile * STEP. Returns (#jumps, sum log^2 of fresh draws, #fresh draws)."""
    ns = n_exo.shape[1]
    G = lev.shape[0]
    lg = np.log(lev)
    alpha = np.empty((ns, G))
    nj = 0.0; s2 = 0.0; nd = 0.0
    for i in range(D):
        for s in range(ns):
            best = -1e300
            for q in range(G):
                x = n_exo[i, s] * lg[q] - lev[q] * prof_step[i, s]
                alpha[s, q] = x
                best = max(best, x)
            for q in range(G):
                alpha[s, q] = np.exp(alpha[s, q] - best)
        z = 0.0
        for q in range(G):
            alpha[0, q] *= prior[q]; z += alpha[0, q]
        for q in range(G):
            alpha[0, q] /= z
        for s in range(1, ns):
            z = 0.0
            for q in range(G):
                alpha[s, q] *= (1.0 - pj) * alpha[s - 1, q] + pj * prior[q]; z += alpha[s, q]
            for q in range(G):
                alpha[s, q] /= z
        # backward pass
        u = unif[0, i, ns - 1]; acc = 0.0; cur = G - 1
        for q in range(G):
            acc += alpha[ns - 1, q]
            if u <= acc:
                cur = q; break
        out[i, ns - 1] = cur
        for s in range(ns - 2, -1, -1):
            keep = (1.0 - pj) * alpha[s, cur]
            jump = pj * prior[cur]
            if unif[1, i, s] < jump / (jump + keep):
                nj += 1.0; s2 += lg[cur] ** 2; nd += 1.0
                u = unif[0, i, s]; acc = 0.0; nxt = G - 1
                for q in range(G):
                    acc += alpha[s, q]
                    if u <= acc:
                        nxt = q; break
                cur = nxt
            out[i, s] = cur
        s2 += lg[out[i, 0]] ** 2; nd += 1.0
    return nj, s2, nd


@njit(cache=False)
def impact(S, v, al, mode):
    if mode == 0:            # cumulative impact within the decision
        return (S + v) ** al - S ** al
    if mode == 1:            # own value only
        return v ** al
    return 1.0               # no volume effect


@njit(cache=False)
def reweigh(p, t, v, role, head, w, al, mode):
    """Recompute the reactivity of the members of the decision led by primary p (time order)."""
    S = v[p]
    w[p] = impact(0.0, v[p], al, mode)
    m = p + 1
    n = t.shape[0]
    while m < n and t[m] - t[p] <= WIN + 0.0015:
        if role[m] == 1 and head[m] == p:
            w[m] = impact(S, v[m], al, mode)
            S += v[m]
        m += 1


@njit(cache=False)
def sweep(t, inst, v, stp, hbin, start, src, gap, lev, li, prof, B, kc, kg, al, mode, pn, qmix, hden,
          role, head, nfol, nch, w, Cm, u, pendo):
    n = t.shape[0]
    hw = WIN / NB_H
    ratio = np.zeros(NFMAX + 1)
    for c in range(NFMAX):
        ratio[c] = (c + 1) * pn[c + 1] / max(pn[c], 1e-300)
    cap = 4096
    wt = np.empty(cap); kd = np.empty(cap, np.int64); who = np.empty(cap, np.int64); lw = np.empty(cap)
    for k in range(n):
        i = inst[k]
        fixed_primary = nfol[k] > 0
        # ---- take k out of its current role
        if role[k] == 1:
            p = head[k]
            nfol[p] -= 1
            role[k] = 0; head[k] = -1          # temporarily: k is its own decision
            reweigh(p, t, v, role, head, w, al, mode)
        elif role[k] == 2:
            nch[head[k]] -= 1
        own = impact(0.0, v[k], al, mode) if not fixed_primary else w[k]
        if fixed_primary:
            base = 0.0
        else:
            base = nch[k] * np.log(own) - own * Cm[k]
        # exogenous primary
        wt[0] = lev[li[i, stp[k]]] * prof[i, hbin[k]] * pn[0]
        kd[0] = 0; who[0] = -1
        lw[0] = base
        m = 1
        for r in range(start[k], start[k + 1]):
            if m >= cap - 2:
                break
            l = src[r]; j = inst[l]
            x = B[i, j] * w[l] * lomax_pdf(gap[r], kc[j], kg[j]) * pn[0]
            wt[m] = x; kd[m] = 2; who[m] = l; lw[m] = base; m += 1
            if (not fixed_primary) and gap[r] > 0.0 and gap[r] <= WIN + 0.0015 and role[l] != 1 and nfol[l] < NFMAX:
                b = min(int(gap[r] / hw), NB_H - 1)
                x = ratio[nfol[l]] * qmix[j, i] * hden[b] / hw
                # reactivity change if k joins decision l
                S = v[l]; d = 0.0; placed = False
                mm = l + 1
                while mm < n and t[mm] - t[l] <= WIN + 0.0015:
                    if mm == k:
                        wk = impact(S, v[k], al, mode)
                        d += nch[k] * np.log(wk) - wk * Cm[k]
                        S += v[k]; placed = True
                    elif role[mm] == 1 and head[mm] == l:
                        wn = impact(S, v[mm], al, mode)
                        if wn != w[mm]:
                            d += nch[mm] * np.log(wn / w[mm]) - (wn - w[mm]) * Cm[mm]
                        S += v[mm]
                    mm += 1
                wt[m] = x; kd[m] = 1; who[m] = l; lw[m] = d; m += 1
        mx = -1e300
        for r in range(m):
            mx = max(mx, lw[r])
        tot = 0.0; endo = 0.0
        for r in range(m):
            wt[r] *= np.exp(lw[r] - mx)
            tot += wt[r]
            if kd[r] == 2 or (kd[r] == 1 and role[who[r]] == 2):
                endo += wt[r]
        pendo[k] = endo / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += wt[r]
            if x <= acc:
                s = r; break
        role[k] = kd[s]; head[k] = who[s]
        if kd[s] == 1:
            nfol[who[s]] += 1
            reweigh(who[s], t, v, role, head, w, al, mode)
        else:
            if kd[s] == 2:
                nch[who[s]] += 1
            if not fixed_primary:
                w[k] = own


@njit(cache=False)
def all_weights(t, v, role, head, w, al, mode):
    n = t.shape[0]
    for k in range(n):
        if role[k] != 1:
            reweigh(k, t, v, role, head, w, al, mode)


@njit(cache=False)
def cum_before(t, v, role, head):
    """Value of the earlier trades of the same decision, per trade."""
    n = t.shape[0]
    S = np.zeros(n)
    run = np.zeros(n)
    for k in range(n):
        if role[k] == 1:
            p = head[k]
            S[k] = run[p]
            run[p] += v[k]
        else:
            run[k] = v[k]
    return S


@njit(cache=False)
def kernel_nll(x, lags, wcens):
    c = np.exp(x[0]); g = np.exp(x[1])
    s = 0.0
    for a in lags:
        s += np.log(max(lomax_pdf(a, c, g), 1e-300))
    z = 0.0
    for b in range(wcens.shape[0]):
        z += wcens[b, 0] * lomax_cdf(wcens[b, 1], c, g)
    return -(s - lags.shape[0] * np.log(z))


def weights_for(al, S, v, mode):
    if mode == 0:
        return (S + v) ** al - S ** al
    if mode == 1:
        return v ** al
    return np.ones_like(v)


def fit(data_dir, mode_name="ref", sweeps=300, seed=0):
    mode = {"ref": 0, "pertrade": 1, "novol": 2, "twostage": 2}[mode_name]
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0
    inst = tr["instrument"].to_numpy(np.int64)
    v = tr["value"].to_numpy(float)
    n = len(t); T = t1 - t0
    ns = int(np.ceil(T / STEP))
    stp = np.minimum((t / STEP).astype(np.int64), ns - 1)
    hbin = (((t + t0) % DAY) // 3600).astype(np.int64) % NPROF
    shour = ((((np.arange(ns) + 0.5) * STEP + t0) % DAY) // 3600).astype(np.int64) % NPROF
    rem = T - t
    start, src, gap = candidate_lists(t)
    cnt_i = np.bincount(inst, minlength=D).astype(float)
    B = np.full((D, D), 0.1); kc = np.full(D, 6.0); kg = np.full(D, 0.6)
    al = 0.5 if mode != 2 else 0.0
    pn = np.r_[0.6, np.full(NFMAX, 0.4 / NFMAX)]
    qmix = np.full((D, D), 1.0 / D); hden = np.full(NB_H, 1.0 / NB_H)
    prof = np.repeat((0.4 * cnt_i / T)[:, None], NPROF, 1)
    lsd = 0.5; pj = 1.0 - np.exp(-STEP / 1800.0)
    lgrid = np.linspace(-3.0, 3.0, GRID); lev = np.exp(lgrid)
    role = np.zeros(n, np.int64); head = np.full(n, -1, np.int64)
    nfol = np.zeros(n, np.int64); nch = np.zeros(n, np.int64)
    w = np.ones(n); all_weights(t, v, role, head, w, al, mode)
    li = np.zeros((D, ns), np.int64); pendo = np.zeros(n)
    burn = sweeps // 2
    accB = np.zeros((D, D)); accA = 0.0; accF = np.zeros(D); nacc = 0
    hw = WIN / NB_H
    labels_keep = []
    for it in range(sweeps):
        prior = np.exp(-0.5 * (lgrid / lsd) ** 2); prior /= prior.sum()
        exo = role == 0
        n_exo = np.zeros((D, ns)); np.add.at(n_exo, (inst[exo], stp[exo]), 1.0)
        prof_step = prof[:, shour] * STEP
        nj, s2, nd = sample_levels(n_exo, prof_step, lev, prior, pj, rng.uniform(size=(2, D, ns)), li)
        Cm = B[:, inst].sum(0) * np.array([lomax_cdf(rem[k], kc[inst[k]], kg[inst[k]]) for k in range(n)]) \
            if it == 0 else Cm_next
        sweep(t, inst, v, stp, hbin, start, src, gap, lev, li, prof, B, kc, kg, al, mode, pn, qmix, hden,
              role, head, nfol, nch, w, Cm, rng.uniform(size=n), pendo)
        # ---------------- M-step
        lsd = float(np.sqrt(s2 / nd)); pj = min(max(nj / ((ns - 1) * D), 1e-6), 0.5)
        exo = role == 0
        num = np.zeros((D, NPROF)); np.add.at(num, (inst[exo], hbin[exo]), 1.0)
        den = np.zeros((D, NPROF))
        for i in range(D):
            np.add.at(den[i], shour, lev[li[i]] * STEP)
        prof = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ev = np.flatnonzero(role == 2); pa = head[ev]
        S = cum_before(t, v, role, head)
        for j in range(D):
            sel = inst[pa] == j
            if sel.sum() < 5:
                continue
            mj = inst == j
            wc = np.column_stack([w[mj], rem[mj]])
            r = minimize(kernel_nll, np.log([kc[j], kg[j]]), args=(gap_of(t, ev[sel], pa[sel]), wc),
                         method="L-BFGS-B", bounds=[(np.log(2.0), np.log(20.0)), (np.log(0.4), np.log(0.9))],
                         options={"maxiter": 30})
            kc[j], kg[j] = np.exp(r.x)
        Gc = np.array([lomax_cdf(rem[k], kc[inst[k]], kg[inst[k]]) for k in range(n)])
        cnt = np.zeros((D, D)); np.add.at(cnt, (inst[ev], inst[pa]), 1.0)
        nchild = np.bincount(pa, minlength=n).astype(float)
        if mode in (0, 1):
            def prof_nll(a):
                ww = weights_for(a, S, v, mode)
                expo = np.bincount(inst, weights=ww * Gc, minlength=D)
                return -(np.sum(nchild * np.log(ww)) - np.sum(cnt * np.log(np.maximum(expo, 1e-300))[None, :]))
            al = float(minimize_scalar(prof_nll, bounds=(AL_LO, AL_HI), method="bounded",
                                       options={"xatol": 1e-4}).x)
        w = weights_for(al, S, v, mode)
        expo = np.bincount(inst, weights=w * Gc, minlength=D)
        B = cnt / np.maximum(expo[None, :], 1e-12)
        Cm_next = B[:, inst].sum(0) * Gc
        prim = role != 1
        hist = np.bincount(nfol[prim], minlength=NFMAX + 1)[:NFMAX + 1].astype(float) + 0.5
        pn = hist / hist.sum()
        fo = np.flatnonzero(role == 1); pf = head[fo]
        qc = np.zeros((D, D)); np.add.at(qc, (inst[pf], inst[fo]), 1.0); qc += 0.5
        qmix = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), NB_H - 1), minlength=NB_H) + 0.5
        hden = hb / hb.sum()
        if it >= burn:
            accB += B; accA += al; accF += np.bincount(inst, weights=pendo, minlength=D) / cnt_i; nacc += 1
            if mode_name == "twostage" and it % 10 == 0:
                labels_keep.append((role.copy(), head.copy()))
    out = dict(B=(accB / nacc).round(4).tolist(), alpha=round(accA / nacc, 4), f=(accF / nacc).round(4).tolist(),
               kc=kc.round(2).tolist(), kg=kg.round(3).tolist(), pn=pn.round(3).tolist(),
               follower_share=float((role == 1).mean()), lsd=round(lsd, 3), dwell=round(STEP / pj, 1))
    if mode_name == "twostage":
        # post-hoc: regress the children counts of the unmarked fit on the cumulative impact (labels averaged)
        als, Bs = [], []
        for rl, hd in labels_keep:
            S = cum_before(t, v, rl, hd)
            ev = np.flatnonzero(rl == 2); pa = hd[ev]
            cnt = np.zeros((D, D)); np.add.at(cnt, (inst[ev], inst[pa]), 1.0)
            nchild = np.bincount(pa, minlength=n).astype(float)

            def prof_nll(a):
                ww = weights_for(a, S, v, 0)
                expo = np.bincount(inst, weights=ww * Gc, minlength=D)
                return -(np.sum(nchild * np.log(ww)) - np.sum(cnt * np.log(np.maximum(expo, 1e-300))[None, :]))
            a = float(minimize_scalar(prof_nll, bounds=(AL_LO, AL_HI), method="bounded").x)
            ww = weights_for(a, S, v, 0)
            Bs.append(cnt / np.bincount(inst, weights=ww * Gc, minlength=D)[None, :]); als.append(a)
        out["B"] = np.mean(Bs, 0).round(4).tolist(); out["alpha"] = round(float(np.mean(als)), 4)
    return out


def gap_of(t, a, b):
    return t[a] - t[b]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--mode", default="ref"); ap.add_argument("--sweeps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    res = fit(a.data, a.mode, a.sweeps, a.seed)
    res["mode"] = a.mode; res["secs"] = round(time.time() - t0, 1)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(a.data, a.mode, res["secs"], "s alpha", res["alpha"])
