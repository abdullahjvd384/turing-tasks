"""Kill-fast bench estimator (task 390027): stochastic EM over the latent role of every trade, #393492's model
(one response matrix B for every trade, bursts after every decision, cause inheritance, hidden level on a 41-point
grid) plus a latent COMMON-SHOCK PARTITION: exogenous primary trades are background (rate L_i(t) s_i(hour)) or
members of a shock cluster (>= 2 members on distinct instruments within W s; cluster density nu pi(S) I(C),
I(C) = int prod_m d(t_m - tau) d tau with the lag law d a histogram on [0, W]; tau integrated out).

Gibbs options for a trade k: background, evoked by an earlier trade (B g), follow-on of an earlier primary,
join an existing shock cluster (ratio pi(S+i) I(C+k) / (pi(S) I(C))), or pair with a background primary l of another
instrument (nu pi({i,j}) I({k,l}) / (L_j s_j)(t_l)); leaving a pair returns the partner to background.

modes: --nonews (#393492's model), --nolevel, --thresh X (deterministic: every background primary pair of
different instruments within X s is treated as one shock pair; no partition sampling).
usage: python ref.py --data-dir D --output F [--sweeps N] [--seed S] [--W 5] [--nonews] [--nolevel]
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

NI = 3
HORIZON = 600.0
DAY_S = 86400.0
STEP_S = 60.0
NBIN = 24
NGRID = 41
LOG_SPAN = 3.0
WIN = 2.0
NH = 8
NCAP = 15
C_BOUNDS = (2.0, 20.0)
G_BOUNDS = (0.4, 0.9)
MAXCAND = 8192
PSEUDO = 0.5
ND = 10          # shock lag histogram bins
EPS_T = 0.0015   # rounding slack on the shock window


@njit(cache=False)
def kern_pdf(s, cc, gg):
    z = 1.0 - (1.0 + HORIZON / cc) ** (-gg)
    return (gg / cc) * (1.0 + s / cc) ** (-(1.0 + gg)) / z


@njit(cache=False)
def kern_cdf(s, cc, gg):
    if s >= HORIZON:
        return 1.0
    z = 1.0 - (1.0 + HORIZON / cc) ** (-gg)
    return (1.0 - (1.0 + s / cc) ** (-gg)) / z


@njit(cache=False)
def kernel_mass(inst, room, cpar, gpar, out):
    for l in range(inst.shape[0]):
        out[l] = kern_cdf(room[l], cpar[inst[l]], gpar[inst[l]])


@njit(cache=False)
def kernel_nll(x, lags, room):
    cc = np.exp(x[0]); gg = np.exp(x[1])
    ll = 0.0
    for s in lags:
        ll += np.log(max(kern_pdf(s, cc, gg), 1e-300))
    mass = 0.0
    for r in room:
        mass += kern_cdf(r, cc, gg)
    return -(ll - lags.shape[0] * np.log(mass))


@njit(cache=False)
def lag_pairs(t):
    n = t.shape[0]
    start = np.zeros(n + 1, np.int64)
    lo = 0
    for k in range(n):
        while t[k] - t[lo] > HORIZON:
            lo += 1
        start[k + 1] = start[k] + (k - lo)
    src = np.zeros(start[n], np.int64); gap = np.zeros(start[n])
    lo = 0; w = 0
    for k in range(n):
        while t[k] - t[lo] > HORIZON:
            lo += 1
        for l in range(lo, k):
            src[w] = l; gap[w] = t[k] - t[l]; w += 1
    return start, src, gap


@njit(cache=False)
def sample_level(inst, slot, exo, prof, slot_bin, nslot, vals, prior, pj, u_jump, u_pick, state, active):
    nq = vals.shape[0]
    lv = np.log(vals)
    if not active:
        for i in range(NI):
            for s in range(nslot):
                state[i, s] = nq // 2
        return 0.0, 0.0, 1.0
    cnt = np.zeros((NI, nslot))
    for k in range(inst.shape[0]):
        if exo[k]:
            cnt[inst[k], slot[k]] += 1.0
    redraw = 0.0; sq = 0.0; nd = 0.0
    fw = np.zeros((nslot, nq))
    for i in range(NI):
        for s in range(nslot):
            ex = prof[i, slot_bin[s]] * STEP_S
            top = -1e300
            for q in range(nq):
                v = cnt[i, s] * lv[q] - vals[q] * ex
                fw[s, q] = v
                if v > top:
                    top = v
            for q in range(nq):
                fw[s, q] = np.exp(fw[s, q] - top)
        z = 0.0
        for q in range(nq):
            fw[0, q] *= prior[q]; z += fw[0, q]
        for q in range(nq):
            fw[0, q] /= z
        for s in range(1, nslot):
            z = 0.0
            for q in range(nq):
                fw[s, q] *= (1.0 - pj) * fw[s - 1, q] + pj * prior[q]; z += fw[s, q]
            for q in range(nq):
                fw[s, q] /= z
        cur = nq - 1; acc = 0.0
        for q in range(nq):
            acc += fw[nslot - 1, q]
            if u_pick[i, nslot - 1] <= acc:
                cur = q; break
        state[i, nslot - 1] = cur
        for s in range(nslot - 2, -1, -1):
            keep = (1.0 - pj) * fw[s, cur]
            jump = pj * prior[cur]
            if u_jump[i, s] < jump / (jump + keep):
                redraw += 1.0; sq += lv[cur] ** 2; nd += 1.0
                acc = 0.0; nxt = nq - 1
                for q in range(nq):
                    acc += fw[s, q]
                    if u_pick[i, s] <= acc:
                        nxt = q; break
                cur = nxt
            state[i, s] = cur
        sq += lv[state[i, 0]] ** 2; nd += 1.0
    return redraw, sq, nd


# ---------------------------------------------------------------- shock clusters
@njit(cache=False)
def clus_integral(ts, m, dh, W, u):
    """int prod_{a<m} d(ts[a] - tau) d tau for the histogram lag density dh (ND bins on [0, W]); if u >= 0 also
    returns a draw of tau from the normalised integrand (u uniform)."""
    bw = W / ND
    lo = -1e300; hi = 1e300
    for a in range(m):
        if ts[a] - W > lo:
            lo = ts[a] - W
        if ts[a] < hi:
            hi = ts[a]
    if hi <= lo:
        return 0.0, 0.0
    pts = np.empty(2 + m * (ND + 1)); npt = 0
    pts[npt] = lo; npt += 1
    pts[npt] = hi; npt += 1
    for a in range(m):
        for b in range(ND + 1):
            x = ts[a] - b * bw
            if x > lo and x < hi:
                pts[npt] = x; npt += 1
    p = np.sort(pts[:npt])
    tot = 0.0
    seg = np.zeros(npt)
    for r in range(npt - 1):
        ln = p[r + 1] - p[r]
        if ln <= 0.0:
            continue
        mid = 0.5 * (p[r] + p[r + 1])
        v = 1.0
        for a in range(m):
            b = int((ts[a] - mid) / bw)
            if b < 0 or b >= ND:
                v = 0.0; break
            v *= dh[b] / bw
        seg[r] = v * ln; tot += v * ln
    if u < 0.0 or tot <= 0.0:
        return tot, 0.0
    x = u * tot; acc = 0.0
    for r in range(npt - 1):
        acc += seg[r]
        if x <= acc and seg[r] > 0.0:
            f = (x - (acc - seg[r])) / seg[r]
            return tot, p[r] + f * (p[r + 1] - p[r])
    return tot, hi


@njit(cache=False)
def subset_code(mask):
    # masks of size >= 2: {0,1}=3 -> 0, {0,2}=5 -> 1, {1,2}=6 -> 2, {0,1,2}=7 -> 3
    if mask == 3:
        return 0
    if mask == 5:
        return 1
    if mask == 6:
        return 2
    if mask == 7:
        return 3
    return -1


@njit(cache=False)
def sweep_roles(t, inst, slot, hbin, start, src, gap, vals, state, prof, B, cpar, gpar, pn, q, h,
                lab, par, nfo, u, pendo, bursts, inherit, news, W, nu, pis, dh, clu, cmem, cfree, nfree, fixed):
    """lab: 0 background exogenous primary, 1 follow-on, 2 evoked primary, 3 shock-cluster primary.
    cmem[c, i]: member of cluster c on instrument i (-1 none). cfree / nfree: stack of free cluster ids."""
    n = inst.shape[0]; bw = WIN / NH
    jan = np.zeros(NCAP + 1)
    for m in range(NCAP):
        jan[m] = (m + 1) * pn[m + 1] / max(pn[m], 1e-300)
    w = np.zeros(MAXCAND); kd = np.zeros(MAXCAND, np.int64); who = np.zeros(MAXCAND, np.int64)
    ts = np.zeros(NI + 1)
    lo_w = 0; hi_w = 0
    for k in range(n):
        if fixed[k]:
            pendo[k] = 0.0
            continue
        leads = nfo[k] > 0
        i = inst[k]
        # remove k from its current state
        if lab[k] == 1:
            nfo[par[k]] -= 1
        elif lab[k] == 3:
            c = clu[k]; cmem[c, i] = -1; clu[k] = -1
            cnt = 0; other = -1
            for a in range(NI):
                if cmem[c, a] >= 0:
                    cnt += 1; other = cmem[c, a]
            if cnt == 1:                      # the partner returns to background
                lab[other] = 0; clu[other] = -1; cmem[c, inst[other]] = -1
                cfree[nfree[0]] = c; nfree[0] += 1
        bgk = vals[state[i, slot[k]]] * prof[i, hbin[k]]
        w[0] = bgk * pn[0]; kd[0] = 0; who[0] = -1
        tot = w[0]; endo = 0.0; m = 1
        for e in range(start[k], start[k + 1]):
            if m >= MAXCAND - 2 * NI - 4:
                break
            l = src[e]; j = inst[l]
            v = B[i, j] * kern_pdf(gap[e], cpar[j], gpar[j]) * pn[0]
            w[m] = v; kd[m] = 2; who[m] = l; tot += v; endo += v; m += 1
            if bursts and (not leads) and gap[e] <= WIN and gap[e] > 0.0 and lab[l] != 1 and nfo[l] < NCAP:
                hb = min(int(gap[e] / bw), NH - 1)
                v = jan[nfo[l]] * q[j, i] * h[hb] / bw
                w[m] = v; kd[m] = 1; who[m] = l; tot += v
                if inherit and lab[l] == 2:
                    endo += v
                m += 1
        if news:
            while t[k] - t[lo_w] > W + EPS_T:
                lo_w += 1
            if hi_w < k:
                hi_w = k
            while hi_w + 1 < n and t[hi_w + 1] - t[k] <= W + EPS_T:
                hi_w += 1
            seen0 = -1; seen1 = -1
            for l in range(lo_w, hi_w + 1):
                if l == k or inst[l] == i:
                    continue
                if lab[l] == 3:
                    c = clu[l]
                    if c == seen0 or c == seen1:
                        continue
                    if seen0 < 0:
                        seen0 = c
                    else:
                        seen1 = c
                    if cmem[c, i] >= 0:
                        continue
                    mm = 0; mask = 0
                    for a in range(NI):
                        if cmem[c, a] >= 0:
                            ts[mm] = t[cmem[c, a]]; mm += 1; mask |= 1 << a
                    if mm >= NI:
                        continue
                    i0, _ = clus_integral(ts, mm, dh, W, -1.0)
                    ts[mm] = t[k]
                    i1, _ = clus_integral(ts, mm + 1, dh, W, -1.0)
                    if i0 <= 0.0 or i1 <= 0.0:
                        continue
                    v = pis[subset_code(mask | (1 << i))] / pis[subset_code(mask)] * i1 / i0 * pn[0]
                    w[m] = v; kd[m] = 3; who[m] = c; tot += v; m += 1
                elif lab[l] == 0:
                    ts[0] = t[l]; ts[1] = t[k]
                    i1, _ = clus_integral(ts, 2, dh, W, -1.0)
                    if i1 <= 0.0:
                        continue
                    bgl = vals[state[inst[l], slot[l]]] * prof[inst[l], hbin[l]]
                    v = nu * pis[subset_code((1 << i) | (1 << inst[l]))] * i1 / max(bgl, 1e-300) * pn[0]
                    w[m] = v; kd[m] = 4; who[m] = l; tot += v; m += 1
        pendo[k] = endo / tot
        x = u[k] * tot; acc = 0.0; pick = m - 1
        for r in range(m):
            acc += w[r]
            if x <= acc:
                pick = r; break
        kk = kd[pick]
        if kk == 0:
            lab[k] = 0; par[k] = -1
        elif kk == 1:
            lab[k] = 1; par[k] = who[pick]; nfo[who[pick]] += 1
        elif kk == 2:
            lab[k] = 2; par[k] = who[pick]
        elif kk == 3:
            c = who[pick]; lab[k] = 3; par[k] = -1; clu[k] = c; cmem[c, i] = k
        else:
            l = who[pick]
            nfree[0] -= 1; c = cfree[nfree[0]]
            lab[k] = 3; par[k] = -1; clu[k] = c; cmem[c, i] = k
            lab[l] = 3; par[l] = -1; clu[l] = c; cmem[c, inst[l]] = l


@njit(cache=False)
def shock_stats(t, cmem, ncl_cap, dh, W, u):
    """Counts per subset code, number of clusters, lag histogram counts from tau draws."""
    sub = np.zeros(4); hist = np.zeros(ND); ncl = 0
    ts = np.zeros(NI)
    bw = W / ND
    for c in range(ncl_cap):
        mm = 0; mask = 0
        for a in range(NI):
            if cmem[c, a] >= 0:
                ts[mm] = t[cmem[c, a]]; mm += 1; mask |= 1 << a
        if mm < 2:
            continue
        ncl += 1
        sub[subset_code(mask)] += 1.0
        _, tau = clus_integral(ts, mm, dh, W, u[c])
        for a in range(mm):
            b = int((ts[a] - tau) / bw)
            if b >= 0 and b < ND:
                hist[b] += 1.0
    return sub, ncl, hist


def thresh_pairs(t, inst, X):
    """Deterministic shortcut: greedy pairs of different-instrument trades within X s (time order)."""
    n = len(t); used = np.zeros(n, bool); pairs = []
    for k in range(n):
        if used[k]:
            continue
        l = k + 1
        while l < n and t[l] - t[k] <= X:
            if not used[l] and inst[l] != inst[k]:
                used[k] = used[l] = True; pairs.append((k, l)); break
            l += 1
    return pairs


def update_kernel(t, inst, lab, par, room, cpar, gpar):
    ev = np.flatnonzero(lab == 2)
    pa = par[ev]
    lags = t[ev] - t[pa]
    for j in range(NI):
        sel = inst[pa] == j
        if sel.sum() < 5:
            continue
        res = minimize(kernel_nll, np.log([cpar[j], gpar[j]]), args=(lags[sel], room[inst == j]), method="L-BFGS-B",
                       bounds=[tuple(np.log(C_BOUNDS)), tuple(np.log(G_BOUNDS))], options={"maxiter": 30})
        cpar[j], gpar[j] = np.exp(res.x)


def update_B(inst, lab, par, mass):
    ev = np.flatnonzero(lab == 2)
    cB = np.zeros((NI, NI)); np.add.at(cB, (inst[ev], inst[par[ev]]), 1.0); cB += PSEUDO
    mB = np.bincount(inst, weights=mass, minlength=NI)
    return cB / np.maximum(mB, 1e-12)[None, :]


def update_bursts(t, inst, lab, par, nfo):
    fo = np.flatnonzero(lab == 1); lead = par[fo]
    hist = np.bincount(nfo[lab != 1], minlength=NCAP + 1)[:NCAP + 1].astype(float) + 0.5
    qc = np.zeros((NI, NI)); np.add.at(qc, (inst[lead], inst[fo]), 1.0); qc += 0.5
    hc = np.bincount(np.minimum(((t[fo] - t[lead]) / (WIN / NH)).astype(int), NH - 1), minlength=NH).astype(float) + 0.5
    return hist / hist.sum(), qc / qc.sum(1, keepdims=True), hc / hc.sum()


def update_profile(inst, hbin, lab, vals, state, slot_bin):
    num = np.zeros((NI, NBIN)); ex = lab == 0
    np.add.at(num, (inst[ex], hbin[ex]), 1.0)
    den = np.zeros((NI, NBIN))
    for i in range(NI):
        np.add.at(den[i], slot_bin, vals[state[i]] * STEP_S)
    return np.maximum(num / np.maximum(den, 1e-12), 1e-12)


def spectral_radius(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def fit(data_dir, sweeps=300, seed=0, level=True, news=True, W=5.0, thresh=0.0):
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t_start, t_end = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t_start
    inst = tr["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, inst = t[o], inst[o]
    n = len(t); span = t_end - t_start
    nslot = int(span / STEP_S)
    slot = np.minimum((t / STEP_S).astype(np.int64), nslot - 1)
    hbin = (((t + t_start) % DAY_S) / 3600.0).astype(np.int64) % NBIN
    slot_bin = ((((np.arange(nslot) + 0.5) * STEP_S + t_start) % DAY_S) / 3600.0).astype(np.int64) % NBIN
    room = span - t
    start, src, gap = lag_pairs(t)
    per_inst = np.bincount(inst, minlength=NI).astype(float)

    B = np.full((NI, NI), 0.1)
    cpar = np.full(NI, 6.0); gpar = np.full(NI, 0.6)
    pn = np.r_[0.8, np.full(NCAP, 0.2 / NCAP)]
    q = np.full((NI, NI), 1.0 / NI); h = np.full(NH, 1.0 / NH)
    prof = np.repeat((0.4 * per_inst / span)[:, None], NBIN, 1)
    lsd = 0.5; pj = 1.0 - np.exp(-STEP_S / 1800.0)
    vals = np.exp(np.linspace(-LOG_SPAN, LOG_SPAN, NGRID))
    lab = np.zeros(n, np.int64); par = np.full(n, -1, np.int64); nfo = np.zeros(n, np.int64)
    state = np.zeros((NI, nslot), np.int64)
    pendo = np.zeros(n); mass = np.zeros(n)
    ncap = n // 2 + 1
    clu = np.full(n, -1, np.int64); cmem = np.full((ncap, NI), -1, np.int64)
    cfree = np.arange(ncap - 1, -1, -1).astype(np.int64); nfree = np.array([ncap], np.int64)
    nu = 0.2 * per_inst.sum() / span / 3.0; pis = np.full(4, 0.25); dh = np.full(ND, 1.0 / ND)
    use_news = news and thresh <= 0.0
    if thresh > 0.0:
        for (k, l) in thresh_pairs(t, inst, thresh):
            lab[k] = lab[l] = 3     # fixed shock pairs: never resampled below (excluded from background)
    fixed = lab == 3

    keep_from = sweeps // 2
    sums = {"B": np.zeros((NI, NI)), "C": np.zeros((NI, NI)), "f": np.zeros(NI), "nu": 0.0, "pis": np.zeros(4),
            "dh": np.zeros(ND), "shock_share": np.zeros(NI)}
    kept = 0
    for sw in range(sweeps):
        prior = np.exp(-0.5 * (np.log(vals) / lsd) ** 2); prior /= prior.sum()
        redraw, sq, nd = sample_level(inst, slot, lab == 0, prof, slot_bin, nslot, vals, prior, pj,
                                      rng.uniform(size=(NI, nslot)), rng.uniform(size=(NI, nslot)), state, level)
        sweep_roles(t, inst, slot, hbin, start, src, gap, vals, state, prof, B, cpar, gpar, pn, q, h,
                    lab, par, nfo, rng.uniform(size=n), pendo, True, True, use_news, W, nu, pis, dh, clu, cmem,
                    cfree, nfree, fixed)
        if level:
            lsd = float(np.sqrt(sq / nd)); pj = min(max(redraw / ((nslot - 1) * NI), 1e-6), 0.5)
        prof = update_profile(inst, hbin, lab, vals, state, slot_bin)
        update_kernel(t, inst, lab, par, room, cpar, gpar)
        kernel_mass(inst, room, cpar, gpar, mass)
        B = update_B(inst, lab, par, mass)
        pn, q, h = update_bursts(t, inst, lab, par, nfo)
        if use_news:
            sub, ncl, hist = shock_stats(t, cmem, ncap, dh, W, rng.uniform(size=ncap))
            nu = max(ncl, 1) / span
            pis = (sub + 0.5) / (sub + 0.5).sum()
            dh = (hist + 0.5) / (hist + 0.5).sum()
        if sw >= keep_from:
            sums["B"] += B
            sums["C"] += float((np.arange(NCAP + 1) * pn).sum()) * q.T
            sums["f"] += np.bincount(inst, weights=pendo, minlength=NI) / per_inst
            sums["nu"] += nu; sums["pis"] += pis; sums["dh"] += dh
            sums["shock_share"] += np.bincount(inst, weights=(lab == 3), minlength=NI) / per_inst
            kept += 1
    est = {k: v / kept for k, v in sums.items()}
    R = spectral_radius(est["B"] @ (np.eye(NI) + est["C"]))
    return {"B": est["B"].tolist(), "R": R, "f": est["f"].tolist(), "nu": est["nu"], "pis": est["pis"].tolist(),
            "dh": est["dh"].round(4).tolist(), "shock_primary_share": est["shock_share"].tolist(),
            "c": cpar.tolist(), "gamma": gpar.tolist(), "pn": pn.round(4).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--sweeps", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--W", type=float, default=5.0)
    ap.add_argument("--nonews", action="store_true"); ap.add_argument("--nolevel", action="store_true")
    ap.add_argument("--thresh", type=float, default=0.0)
    a = ap.parse_args()
    t0 = time.time()
    res = fit(a.data_dir, a.sweeps, a.seed, not a.nolevel, not a.nonews, a.W, a.thresh)
    res["seconds"] = round(time.time() - t0, 1)
    with open(a.output, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
