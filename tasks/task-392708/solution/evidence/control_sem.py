"""Switchable stochastic EM behind the negative science controls of #392708 (and the reference, mode ref).

Same algorithm as solution/estimate.py, with switches that remove one ingredient each:
  --weight cum | own | none   impact weight: cumulative per instrument within the decision (correct), the trade's
                              own value v^alpha (per-trade marks), or 1 (no marks, #393492's model; alpha unused)
  --level jump | none | hourblocks | smooth:<sd_steps>
                              hidden level: Markov jump grid (FFBS, as the reference), constant 1, a free level per
                              clock hour of the record, or a Gaussian smoother of the exogenous primaries
                              (iterated with the fit; sd in 60-s steps)
  --bursts on | off           later trades allowed (off: every trade is a primary trade)
  --inherit on | off          later trades of evoked decisions counted endogenous (off: scored exogenous)
  --aggregate                 later trades fixed by the 2-s rule (a trade within 2 s of an open decision's first
                              trade joins it; Filimonov-Sornette aggregation), only primaries' causes sampled
  --twostage                  fit with --weight none, then alpha and B re-estimated from the sampled labels with
                              the cumulative impact weight (post-hoc regression of the offspring on the marks)
usage: python control_sem.py DATA_DIR OUT.json [switches]
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize, minimize_scalar

D = 3
SUPPORT = 600.0
WIN = 2.0
EDGE = WIN + 0.0015          # later-trade window on millisecond-rounded times
NB_H = 8
NFMAX = 15
GRID = 41
STEP = 60.0
DAY = 86400.0
NPROF = 24
ALPHA_LO, ALPHA_HI = 0.25, 0.75
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
SWEEPS = 400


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
    """For every trade, the earlier trades within SUPPORT seconds (CSR layout) and the lags."""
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
    """Markov jump level on a log grid for every instrument (forward filter, backward sample).
    n_exo[i, s]: exogenous primaries of instrument i in step s; prof_step[i, s]: profile x STEP.
    Returns (#jumps, sum of squared log levels of the fresh draws, #fresh draws)."""
    ns = n_exo.shape[1]
    G = lev.shape[0]
    lg = np.log(lev)
    fw = np.empty((ns, G))
    nj = 0.0
    s2 = 0.0
    nd = 0.0
    for i in range(D):
        for s in range(ns):
            best = -1e300
            for q in range(G):
                x = n_exo[i, s] * lg[q] - lev[q] * prof_step[i, s]
                fw[s, q] = x
                if x > best:
                    best = x
            for q in range(G):
                fw[s, q] = np.exp(fw[s, q] - best)
        z = 0.0
        for q in range(G):
            fw[0, q] *= prior[q]
            z += fw[0, q]
        for q in range(G):
            fw[0, q] /= z
        for s in range(1, ns):
            z = 0.0
            for q in range(G):
                fw[s, q] *= (1.0 - pj) * fw[s - 1, q] + pj * prior[q]
                z += fw[s, q]
            for q in range(G):
                fw[s, q] /= z
        u = unif[0, i, ns - 1]
        acc = 0.0
        cur = G - 1
        for q in range(G):
            acc += fw[ns - 1, q]
            if u <= acc:
                cur = q
                break
        out[i, ns - 1] = cur
        for s in range(ns - 2, -1, -1):
            keep = (1.0 - pj) * fw[s, cur]
            jump = pj * prior[cur]
            if unif[1, i, s] < jump / (jump + keep):
                nj += 1.0
                s2 += lg[cur] ** 2
                nd += 1.0
                u = unif[0, i, s]
                acc = 0.0
                nxt = G - 1
                for q in range(G):
                    acc += fw[s, q]
                    if u <= acc:
                        nxt = q
                        break
                cur = nxt
            out[i, s] = cur
        s2 += lg[out[i, 0]] ** 2
        nd += 1.0
    return nj, s2, nd


@njit(cache=False)
def wfun(r, x, al, wmode):
    if wmode == 0:
        return (r + x) ** al - r ** al
    if wmode == 1:
        return x ** al
    return 1.0


@njit(cache=False)
def reweigh(p, t, inst, v, role, head, w, al, wmode):
    """Impact weights of the trades of the decision led by primary p, in time order, per instrument."""
    run = np.zeros(D)
    w[p] = wfun(0.0, v[p], al, wmode)
    run[inst[p]] = v[p]
    n = t.shape[0]
    m = p + 1
    while m < n and t[m] - t[p] <= EDGE:
        if role[m] == 1 and head[m] == p:
            r = run[inst[m]]
            w[m] = wfun(r, v[m], al, wmode)
            run[inst[m]] = r + v[m]
        m += 1


@njit(cache=False)
def sweep(t, inst, v, stp, hbin, start, src, gap, lam, prof, B, kc, kg, al, pn, qmix, hden,
          role, head, nfol, nch, w, Cm, u, pendo, wmode, allow_burst, forced, inherit):
    """One Gibbs sweep over the roles in time order. role: 0 exogenous primary, 1 later trade, 2 evoked primary;
    head: the primary (role 1) or the parent trade (role 2); nfol: later trades of a primary; nch: evoked
    decisions of a trade; w: impact weights; Cm: integrated evocation intensity per unit weight."""
    n = t.shape[0]
    hw = WIN / NB_H
    ratio = np.zeros(NFMAX + 1)
    for c in range(NFMAX):
        ratio[c] = (c + 1) * pn[c + 1] / max(pn[c], 1e-300)
    cap = 4096
    wt = np.empty(cap)
    lw = np.empty(cap)
    kd = np.empty(cap, np.int64)
    who = np.empty(cap, np.int64)
    run = np.zeros(D)
    for k in range(n):
        i = inst[k]
        if forced[k] >= 0:                   # aggregation: later trade fixed by the 2-s rule
            pendo[k] = 1.0 if (inherit and role[forced[k]] == 2) else 0.0
            continue
        leads = nfol[k] > 0                  # a trade with later trades of its own stays a primary trade
        if role[k] == 1:
            p = head[k]
            nfol[p] -= 1
            role[k] = 0
            head[k] = -1
            reweigh(p, t, inst, v, role, head, w, al, wmode)
        elif role[k] == 2:
            nch[head[k]] -= 1
        own = w[k] if leads else wfun(0.0, v[k], al, wmode)
        base = 0.0 if leads else nch[k] * np.log(own) - own * Cm[k]
        wt[0] = lam[i, stp[k]] * prof[i, hbin[k]] * pn[0]
        lw[0] = base
        kd[0] = 0
        who[0] = -1
        m = 1
        for r in range(start[k], start[k + 1]):
            if m >= cap - 2:
                break
            l = src[r]
            j = inst[l]
            wt[m] = B[i, j] * w[l] * lomax_pdf(gap[r], kc[j], kg[j]) * pn[0]
            lw[m] = base
            kd[m] = 2
            who[m] = l
            m += 1
            if allow_burst and forced[k] == -2 and (not leads) and gap[r] > 0.0 and gap[r] <= EDGE and role[l] != 1 and nfol[l] < NFMAX:
                b = min(int(gap[r] / hw), NB_H - 1)
                # change of the log-likelihood of the evoked decisions if k joins the decision of l
                for x in range(D):
                    run[x] = 0.0
                run[j] = v[l]
                d = 0.0
                mm = l + 1
                while mm < n and t[mm] - t[l] <= EDGE:
                    if mm == k:
                        rr = run[i]
                        wk = wfun(rr, v[k], al, wmode)
                        d += nch[k] * np.log(wk) - wk * Cm[k]
                        run[i] = rr + v[k]
                    elif role[mm] == 1 and head[mm] == l:
                        rr = run[inst[mm]]
                        wn = wfun(rr, v[mm], al, wmode)
                        if wn != w[mm]:
                            d += nch[mm] * np.log(wn / w[mm]) - (wn - w[mm]) * Cm[mm]
                        run[inst[mm]] = rr + v[mm]
                    mm += 1
                wt[m] = ratio[nfol[l]] * qmix[j, i] * hden[b] / hw
                lw[m] = d
                kd[m] = 1
                who[m] = l
                m += 1
        mx = -1e300
        for r in range(m):
            if lw[r] > mx:
                mx = lw[r]
        tot = 0.0
        endo = 0.0
        for r in range(m):
            wt[r] *= np.exp(lw[r] - mx)
            tot += wt[r]
            if kd[r] == 2 or (inherit and kd[r] == 1 and role[who[r]] == 2):
                endo += wt[r]
        pendo[k] = endo / tot
        x = u[k] * tot
        acc = 0.0
        s = m - 1
        for r in range(m):
            acc += wt[r]
            if x <= acc:
                s = r
                break
        role[k] = kd[s]
        head[k] = who[s]
        if kd[s] == 1:
            nfol[who[s]] += 1
            reweigh(who[s], t, inst, v, role, head, w, al, wmode)
        else:
            if kd[s] == 2:
                nch[who[s]] += 1
            if not leads:
                w[k] = own


@njit(cache=False)
def prior_value(t, inst, v, role, head):
    """Per trade: value of the earlier trades of its decision on its own instrument."""
    n = t.shape[0]
    S = np.zeros(n)
    run = np.zeros((n, D))
    for k in range(n):
        if role[k] == 1:
            p = head[k]
            S[k] = run[p, inst[k]]
            run[p, inst[k]] += v[k]
        else:
            run[k, inst[k]] = v[k]
    return S


@njit(cache=False)
def kernel_nll(x, lags, wts, rem):
    c = np.exp(x[0])
    g = np.exp(x[1])
    s = 0.0
    for a in lags:
        s += np.log(max(lomax_pdf(a, c, g), 1e-300))
    z = 0.0
    for b in range(wts.shape[0]):
        z += wts[b] * lomax_cdf(rem[b], c, g)
    return -(s - lags.shape[0] * np.log(z))


@njit(cache=False)
def censored_mass(inst, rem, kc, kg):
    out = np.empty(inst.shape[0])
    for k in range(inst.shape[0]):
        out[k] = lomax_cdf(rem[k], kc[inst[k]], kg[inst[k]])
    return out


def weights(a, S, v, wmode):
    if wmode == 0:
        return (S + v) ** a - S ** a
    if wmode == 1:
        return v ** a
    return np.ones_like(v)


def fit(data_dir, sweeps=SWEEPS, seed=0, weight="cum", level="jump", bursts=True, inherit=True,
        aggregate=False, twostage=False):
    wmode = {"cum": 0, "own": 1, "none": 2}["none" if twostage else weight]
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0
    inst = tr["instrument"].to_numpy(np.int64)
    v = tr["value"].to_numpy(float)
    o = np.argsort(t, kind="stable")
    t, inst, v = t[o], inst[o], v[o]
    n = len(t)
    T = t1 - t0
    ns = int(np.ceil(T / STEP))
    stp = np.minimum((t / STEP).astype(np.int64), ns - 1)
    hbin = (((t + t0) % DAY) // 3600).astype(np.int64) % NPROF
    shour = ((((np.arange(ns) + 0.5) * STEP + t0) % DAY) // 3600).astype(np.int64) % NPROF
    rem = T - t
    start, src, gap = candidate_lists(t)
    cnt_i = np.bincount(inst, minlength=D).astype(float)
    B = np.full((D, D), 0.1)
    kc = np.full(D, 6.0)
    kg = np.full(D, 0.6)
    al = 0.5
    pn = np.r_[0.6, np.full(NFMAX, 0.4 / NFMAX)]
    qmix = np.full((D, D), 1.0 / D)
    hden = np.full(NB_H, 1.0 / NB_H)
    prof = np.repeat((0.4 * cnt_i / T)[:, None], NPROF, 1)
    lsd = 0.5
    pj = 1.0 - np.exp(-STEP / 1800.0)
    lgrid = np.linspace(-3.0, 3.0, GRID)
    lev = np.exp(lgrid)
    role = np.zeros(n, np.int64)
    head = np.full(n, -1, np.int64)
    nfol = np.zeros(n, np.int64)
    nch = np.zeros(n, np.int64)
    w = weights(al, np.zeros(n), v, wmode)
    forced = np.full(n, -2, np.int64)
    if aggregate:
        c0 = -1
        for k in range(n):
            if c0 >= 0 and t[k] - t[c0] <= EDGE:
                forced[k] = c0
                role[k] = 1
                head[k] = c0
                nfol[c0] += 1
            else:
                forced[k] = -1
                c0 = k
    lam = np.ones((D, ns))
    keep_labels = []
    li = np.zeros((D, ns), np.int64)
    pendo = np.zeros(n)
    Gc = censored_mass(inst, rem, kc, kg)
    Cm = B[:, inst].sum(0) * Gc
    burn = sweeps // 2
    accB = np.zeros((D, D))
    accA = 0.0
    accF = np.zeros(D)
    nacc = 0
    hw = WIN / NB_H
    for it in range(sweeps):
        prior = np.exp(-0.5 * (lgrid / lsd) ** 2)
        prior /= prior.sum()
        exo = role == 0
        n_exo = np.zeros((D, ns))
        np.add.at(n_exo, (inst[exo], stp[exo]), 1.0)
        prof_step = prof[:, shour] * STEP
        if level == "jump":
            nj, s2, nd = sample_levels(n_exo, prof_step, lev, prior, pj, rng.uniform(size=(2, D, ns)), li)
            lam = lev[li]
        elif level == "none":
            lam = np.ones((D, ns))
        elif level == "hourblocks":
            blk = np.arange(ns) // 60
            nb = int(blk[-1]) + 1
            for i in range(D):
                c_ = np.bincount(blk, weights=n_exo[i], minlength=nb)
                e_ = np.bincount(blk, weights=prof_step[i], minlength=nb)
                lam[i] = np.maximum(c_ / np.maximum(e_, 1e-12), 1e-3)[blk]
        else:
            sd_ = float(level.split(":")[1])
            for i in range(D):
                r0 = 0.5 * prof_step[i].mean()
                lam[i] = np.clip((gaussian_filter1d(n_exo[i], sd_, mode="nearest") + r0)
                                 / (gaussian_filter1d(prof_step[i], sd_, mode="nearest") + r0), 0.05, 20.0)
        sweep(t, inst, v, stp, hbin, start, src, gap, lam, prof, B, kc, kg, al, pn, qmix, hden,
              role, head, nfol, nch, w, Cm, rng.uniform(size=n), pendo, wmode, bursts, forced, inherit)
        # ---- M-step
        if level == "jump":
            lsd = float(np.sqrt(s2 / nd))
            pj = min(max(nj / ((ns - 1) * D), 1e-6), 0.5)
        exo = role == 0
        num = np.zeros((D, NPROF))
        np.add.at(num, (inst[exo], hbin[exo]), 1.0)
        den = np.zeros((D, NPROF))
        for i in range(D):
            np.add.at(den[i], shour, lam[i] * STEP)
        prof = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ev = np.flatnonzero(role == 2)
        pa = head[ev]
        for j in range(D):
            sel = inst[pa] == j
            if sel.sum() < 5:
                continue
            mj = inst == j
            r = minimize(kernel_nll, np.log([kc[j], kg[j]]), args=(t[ev[sel]] - t[pa[sel]], w[mj], rem[mj]),
                         method="L-BFGS-B", bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],
                         options={"maxiter": 30})
            kc[j], kg[j] = np.exp(r.x)
        Gc = censored_mass(inst, rem, kc, kg)
        cnt = np.zeros((D, D))
        np.add.at(cnt, (inst[ev], inst[pa]), 1.0)
        nchild = np.bincount(pa, minlength=n).astype(float)
        S = prior_value(t, inst, v, role, head)

        def profile(a):
            ww = weights(a, S, v, wmode)
            expo = np.bincount(inst, weights=ww * Gc, minlength=D)
            return -(np.sum(nchild * np.log(ww)) - np.sum(cnt.sum(0) * np.log(np.maximum(expo, 1e-300))))

        if wmode != 2:
            al = float(minimize_scalar(profile, bounds=(ALPHA_LO, ALPHA_HI), method="bounded",
                                       options={"xatol": 1e-5}).x)
        w = weights(al, S, v, wmode)
        expo = np.bincount(inst, weights=w * Gc, minlength=D)
        B = cnt / np.maximum(expo[None, :], 1e-12)
        Cm = B[:, inst].sum(0) * Gc
        prim = role != 1
        hist = np.bincount(nfol[prim], minlength=NFMAX + 1)[:NFMAX + 1].astype(float) + 0.5
        pn = hist / hist.sum()
        fo = np.flatnonzero(role == 1)
        pf = head[fo]
        qc = np.zeros((D, D))
        np.add.at(qc, (inst[pf], inst[fo]), 1.0)
        qc += 0.5
        qmix = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(np.int64), NB_H - 1), minlength=NB_H) + 0.5
        hden = hb / hb.sum()
        if it >= burn:
            accB += B
            accA += al
            accF += np.bincount(inst, weights=pendo, minlength=D) / cnt_i
            nacc += 1
            if twostage and (it - burn) % 10 == 0:
                keep_labels.append((role.copy(), head.copy(), Gc.copy()))
    if twostage:
        als, Bs = [], []
        for rl, hd, gc in keep_labels:
            S = prior_value(t, inst, v, rl, hd)
            ev = np.flatnonzero(rl == 2)
            pa = hd[ev]
            cnt = np.zeros((D, D))
            np.add.at(cnt, (inst[ev], inst[pa]), 1.0)
            nchild = np.bincount(pa, minlength=n).astype(float)

            def prof2(a):
                ww = weights(a, S, v, 0)
                expo = np.bincount(inst, weights=ww * gc, minlength=D)
                return -(np.sum(nchild * np.log(ww)) - np.sum(cnt.sum(0) * np.log(np.maximum(expo, 1e-300))))
            a_ = float(minimize_scalar(prof2, bounds=(ALPHA_LO, ALPHA_HI), method="bounded").x)
            ww = weights(a_, S, v, 0)
            Bs.append(cnt / np.bincount(inst, weights=ww * gc, minlength=D)[None, :])
            als.append(a_)
        accB = np.mean(Bs, 0) * nacc
        accA = float(np.mean(als)) * nacc
    if wmode == 2 and not twostage:
        accA = 0.5 * nacc                    # no exponent in this model: the midpoint of the stated range
    return dict(B=accB / nacc, alpha=accA / nacc, f=accF / nacc, c=kc, gamma=kg, pn=pn, qmix=qmix,
                later_share=float((role == 1).mean()), level_sd=lsd, dwell=STEP / pj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--weight", default="cum")
    ap.add_argument("--level", default="jump")
    ap.add_argument("--bursts", default="on")
    ap.add_argument("--inherit", default="on")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--twostage", action="store_true")
    ap.add_argument("--sweeps", type=int, default=SWEEPS)
    a = ap.parse_args()
    est = fit(a.data, a.sweeps, 0, a.weight, a.level, a.bursts == "on", a.inherit == "on", a.aggregate, a.twostage)
    B = np.where(est["B"] < 1e-4, 0.0, est["B"])
    out = {"reaction_matrix": [[float(x) for x in row] for row in B.round(6)],
           "impact_exponent": float(round(est["alpha"], 6)),
           "endogenous_fraction": [float(x) for x in np.clip(est["f"], 0, 1).round(6)],
           "diag": {"c": est["c"].round(3).tolist(), "gamma": est["gamma"].round(3).tolist(),
                    "later_share": est["later_share"]}}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
