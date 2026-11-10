"""Reference estimator for paired-salience-cascades (task #404488).

Model (the stated one, with every unstated part made flexible):
  * responses: a call of species j carrying the salience pair (x, y) evokes Poisson(A[j, j] x) calls of its own
    species and Poisson(A[i, j] y) calls of each other species i, at delays d + Lomax(c_j, gamma_j) truncated to
    [d, 600] s, with the stated reply floors d = 1.2 s (own species) and 0.3 s (other species) and the stated class
    2 <= c_j <= 8 s, 1 <= gamma_j <= 1.5;
  * salience pairs: independent across calls, with a joint law pi on a 21 x 21 grid of [0, 10]^2 (A and the grid
    scale trade off per audience, so the reported matrix is A with its diagonal times E_pi[x] and its other entries
    times E_pi[y]);
  * exogenous calls: a Cox process L_i(t) phi_i(hour), phi a 96-bin (15-min) daily profile and L_i a hidden level on
    a 41-point log grid per 60-s step; between steps the level stays, drifts one grid step, or is redrawn from a
    log-normal prior (probabilities estimated), sampled by forward filtering / backward sampling;
  * co-evoked calls: an exogenous call leads a cluster of n >= 0 followers 0.2-2 s later; the count law (n <= 10),
    the follower-species matrix and an 8-bin delay histogram are unrestricted and estimated.

Fit: stochastic EM. A Gibbs sweep in time order relabels every call (exogenous leader, follower of an earlier leader,
or response to an earlier call within 600 s) with the salience pairs integrated out: making call k of species i a
response of call l of species j has weight A[i, j] g_j(lag) times E_pi[x | n_c, n_h] (i = j) or E_pi[y | n_c, n_h]
(i != j), the posterior mean of the matching salience of l given its current numbers of conspecific and
heterospecific responses (k excluded) and its exposure. Each sweep then updates the level paths, the daily profile,
the cluster laws, A, the kernel (profile likelihood per evoking species with end-of-record censoring) and pi.

Salience moments: early responses (less than 2 s after the call) are confounded with co-evoked calls, and an
unrestricted grid law refitted by EM to one imputation per sweep drifts towards a smoother, less correlated law
that the imputation then follows. So Var x, Var y and corr(x, y) are the factorial-moment estimates from the imputed
responses later than 2 s (E[n_c (n_c - 1)] = M_c^2 E[x^2], E[n_h (n_h - 1)] = M_h^2 E[y^2], E[n_c n_h] = M_c M_h
E[x y], each call's M its species' mean count times its kernel mass beyond 2 s within the record), and each
sweep's pi is the EM-updated grid law (LAW_INNER steps, for its shape) tilted to those moments (the law closest in
Kullback-Leibler divergence with means 1 and the estimated second moments).

300 sweeps; the estimate averages the second half. A wall-time guard stops the sweeps after 540 s (the estimate
then averages the second half of the completed sweeps).

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

NS = 3                 # species
LAG = 600.0            # kernel support (s)
WIN = 2.0              # co-evoked window (s): [WLO, WIN]
WLO = 0.2
DCON, DHET = 1.2, 0.3  # stated reply floors (s): own species, other species
DAY = 86400.0
STEP = 60.0            # level step (s)
NBIN = 96              # daily profile bins (15 min)
NLEV = 41              # level grid
LOGSPAN = 3.0
NH = 8                 # follower delay bins
NFMAX = 10             # largest cluster
CLO, CHI, GLO, GHI = 2.0, 8.0, 1.0, 1.5     # stated kernel class
LAW_INNER = 20                        # EM iterations of the salience law per sweep
REPORT = "moments"     # salience moments: factorial moments of the imputed counts (or "law")
MCUT = 2.0             # moments from responses later than MCUT s (outside the co-evoked window)
MHI = 600.0            # ... and not later than MHI s (60 s tested: no gain)
LAW_MODE = "hybrid"    # salience-law step: "hybrid" (grid EM, then tilted to the count moments), "tilt", "npmle"
POOL = 1                              # sweeps whose counts are pooled in the law's M-step (Monte Carlo EM)
SG = np.linspace(0.0, 10.0, 21)       # salience grid per audience
NTAB = 24              # table size for posterior means (counts below NTAB)
SWEEPS = 300
TIME_BUDGET = 540.0


@njit(cache=False)
def candidate_parents(t):
    n = t.shape[0]
    start = np.zeros(n + 1, np.int64)
    lo = 0
    for k in range(n):
        while t[k] - t[lo] > LAG:
            lo += 1
        start[k + 1] = start[k] + (k - lo)
    par = np.empty(start[n], np.int64)
    gap = np.empty(start[n])
    lo = 0; idx = 0
    for k in range(n):
        while t[k] - t[lo] > LAG:
            lo += 1
        for l in range(lo, k):
            par[idx] = l; gap[idx] = t[k] - t[l]; idx += 1
    return start, par, gap


@njit(cache=False)
def kdens(s, c, g, d):
    """Delay density: reply floor d plus a Lomax(c, g) delay, truncated to [d, LAG]."""
    if s < d or s > LAG:
        return 0.0
    return (g / c) * (1.0 + (s - d) / c) ** (-(1.0 + g)) / (1.0 - (1.0 + (LAG - d) / c) ** (-g))


@njit(cache=False)
def kcdf(s, c, g, d):
    if s <= d:
        return 0.0
    if s >= LAG:
        return 1.0
    return (1.0 - (1.0 + (s - d) / c) ** (-g)) / (1.0 - (1.0 + (LAG - d) / c) ** (-g))


@njit(cache=False)
def pair_post_mean(lpi, gx, gy, a, b, mc, mh):
    """(E[x | a, b], E[y | a, b]) under pi with Poisson(x mc) and Poisson(y mh) counts a and b."""
    G = gx.shape[0]
    best = -1e300
    lw = np.empty(G)
    for g in range(G):
        v = lpi[g]
        if a > 0:
            if gx[g] <= 0.0:
                lw[g] = -1e300; continue
            v += a * math.log(gx[g])
        if b > 0:
            if gy[g] <= 0.0:
                lw[g] = -1e300; continue
            v += b * math.log(gy[g])
        v -= gx[g] * mc + gy[g] * mh
        lw[g] = v
        if v > best:
            best = v
    s0 = 0.0; sx = 0.0; sy = 0.0
    for g in range(G):
        if lw[g] <= -1e299:
            continue
        w = math.exp(lw[g] - best)
        s0 += w; sx += w * gx[g]; sy += w * gy[g]
    return sx / s0, sy / s0


@njit(cache=False)
def level_ffbs(sp, stp, exo, phi, hb_step, nst, lgrid, prior, pj, pd_, uu, lev):
    """Sample every species' level path given its exogenous calls. Transition per step: stay, drift one grid step
    (reflected at the ends), or redraw from the prior. Returns move counts and the sum of squared redrawn logs."""
    Q = lgrid.shape[0]
    cnt = np.zeros((NS, nst))
    for k in range(sp.shape[0]):
        if exo[k]:
            cnt[sp[k], stp[k]] += 1.0
    al = np.empty((nst, Q))
    nstay = 0.0; ndrift = 0.0; njump = 0.0; ssq = 0.0
    ps = 1.0 - pj - pd_
    Lv = np.exp(lgrid)
    for i in range(NS):
        for t in range(nst):
            ex = phi[i, hb_step[t]] * STEP
            mx = -1e300
            for q in range(Q):
                v = cnt[i, t] * lgrid[q] - Lv[q] * ex
                al[t, q] = v
                if v > mx:
                    mx = v
            for q in range(Q):
                al[t, q] = math.exp(al[t, q] - mx)
            if t == 0:
                for q in range(Q):
                    al[0, q] *= prior[q]
            else:
                tmp0 = al[t - 1, 0]
                for q in range(Q):
                    lo = al[t - 1, q - 1] if q > 0 else al[t - 1, 0]
                    hi = al[t - 1, q + 1] if q < Q - 1 else al[t - 1, Q - 1]
                    al[t, q] *= ps * al[t - 1, q] + 0.5 * pd_ * (lo + hi) + pj * prior[q]
            tot = 0.0
            for q in range(Q):
                tot += al[t, q]
            for q in range(Q):
                al[t, q] /= tot
        # backward sampling with the move type
        u = uu[i, nst - 1, 0]; acc = 0.0; cur = Q - 1
        for q in range(Q):
            acc += al[nst - 1, q]
            if u <= acc:
                cur = q; break
        lev[i, nst - 1] = cur
        for t in range(nst - 2, -1, -1):
            w_stay = ps * al[t, cur]
            lo = cur - 1 if cur > 0 else 0
            hi = cur + 1 if cur < Q - 1 else Q - 1
            w_lo = 0.5 * pd_ * al[t, lo]
            w_hi = 0.5 * pd_ * al[t, hi]
            w_j = pj * prior[cur]
            tot = w_stay + w_lo + w_hi + w_j
            x = uu[i, t, 0] * tot
            if x < w_stay:
                nstay += 1.0
            elif x < w_stay + w_lo:
                ndrift += 1.0; cur = lo
            elif x < w_stay + w_lo + w_hi:
                ndrift += 1.0; cur = hi
            else:
                # redraw: the state at t is drawn from the filter alone; record the redrawn value
                njump += 1.0; ssq += lgrid[cur] ** 2
                v = uu[i, t, 1]; acc = 0.0; nq = Q - 1
                for q in range(Q):
                    acc += al[t, q]
                    if v <= acc:
                        nq = q; break
                cur = nq
            lev[i, t] = cur
        njump += 1.0; ssq += lgrid[lev[i, 0]] ** 2
    return nstay, ndrift, njump, ssq


@njit(cache=False)
def sweep(sp, stp, hbin, start, par, gap, Lv, lev, phi, A, kc, kg, pcl, qmix, hdel, lab, parent, nfol, ncon,
          nhet, uu, presp, Tc, Th, tail, lpi, gx, gy):
    """Relabel every call in time order. lab: 0 exogenous leader, 1 co-evoked follower, 2 response."""
    n = sp.shape[0]
    hw = (WIN - WLO) / NH
    ratio = np.zeros(NFMAX + 1)
    for m in range(NFMAX):
        ratio[m] = (m + 1) * pcl[m + 1] / max(pcl[m], 1e-300)
    cap = 8192
    wt = np.empty(cap); kind = np.empty(cap, np.int64); src = np.empty(cap, np.int64)
    het = np.zeros(NS)
    for j in range(NS):
        for i in range(NS):
            if i != j:
                het[j] += A[i, j]
    for k in range(n):
        if lab[k] == 0 and nfol[k] > 0:
            presp[k] = 0.0
            continue
        if lab[k] == 1:
            nfol[parent[k]] -= 1
        elif lab[k] == 2:
            l = parent[k]
            if sp[k] == sp[l]:
                ncon[l] -= 1
            else:
                nhet[l] -= 1
        i = sp[k]
        wt[0] = Lv[lev[i, stp[k]]] * phi[i, hbin[k]] * pcl[0]; kind[0] = 0; src[0] = -1
        tot = wt[0]; tresp = 0.0; m = 1
        for pp in range(start[k], start[k + 1]):
            if m >= cap - 2:
                break
            l = par[pp]; j = sp[l]; s = gap[pp]
            a = ncon[l]; b = nhet[l]
            d = DCON if i == j else DHET
            if s >= d:
                if tail[l] >= LAG and a < NTAB and b < NTAB:
                    e = Tc[j, a, b] if i == j else Th[j, a, b]
                else:
                    ex, ey = pair_post_mean(lpi, gx, gy, a, b, A[j, j] * kcdf(tail[l], kc[j], kg[j], DCON),
                                            het[j] * kcdf(tail[l], kc[j], kg[j], DHET))
                    e = ex if i == j else ey
                v = A[i, j] * kdens(s, kc[j], kg[j], d) * e
                wt[m] = v; kind[m] = 2; src[m] = l; tot += v; tresp += v; m += 1
            if s <= WIN + 0.0015 and s >= WLO - 0.0015 and lab[l] == 0 and nfol[l] < NFMAX:
                hbk = min(max(int((s - WLO) / hw), 0), NH - 1)
                v = ratio[nfol[l]] * qmix[j, i] * hdel[hbk] / hw
                wt[m] = v; kind[m] = 1; src[m] = l; tot += v; m += 1
        presp[k] = tresp / tot
        x = uu[k] * tot; acc = 0.0; pick = m - 1
        for r in range(m):
            acc += wt[r]
            if x <= acc:
                pick = r; break
        lab[k] = kind[pick]; parent[k] = src[pick]
        if kind[pick] == 1:
            nfol[src[pick]] += 1
        elif kind[pick] == 2:
            l = src[pick]
            if sp[l] == i:
                ncon[l] += 1
            else:
                nhet[l] += 1


@njit(cache=False)
def kernel_negll(x, gaps, dg, tails, wc, wh):
    """Profile negative log-likelihood of one evoking species' kernel (A profiled out per audience): response lags
    gaps with reply floors dg; censoring masses sum_l w_l F(tail_l) per audience (conspecific wc, heterospecific wh)."""
    c = math.exp(x[0]); g = math.exp(x[1])
    v = 0.0; nc = 0.0; nh = 0.0
    for k in range(gaps.shape[0]):
        v += math.log(max(kdens(gaps[k], c, g, dg[k]), 1e-300))
        if dg[k] == DCON:
            nc += 1.0
        else:
            nh += 1.0
    mc = 0.0; mh = 0.0
    for b in range(tails.shape[0]):
        mc += wc[b] * kcdf(tails[b], c, g, DCON)
        mh += wh[b] * kcdf(tails[b], c, g, DHET)
    if nc > 0:
        v -= nc * math.log(max(mc, 1e-300))
    if nh > 0:
        v -= nh * math.log(max(mh, 1e-300))
    return -v


@njit(cache=False)
def law_step(lpi, gx, gy, a_arr, b_arr, mc_arr, mh_arr, mult, ex_out, ey_out):
    """Average posterior of the grid over the groups (a, b, mc, mh) with multiplicities; also the posterior means."""
    G = gx.shape[0]
    acc = np.zeros(G)
    lw = np.empty(G)
    tot_mult = 0.0
    for r in range(a_arr.shape[0]):
        a = a_arr[r]; b = b_arr[r]; mc = mc_arr[r]; mh = mh_arr[r]
        best = -1e300
        for g in range(G):
            v = lpi[g]
            ok = True
            if a > 0:
                if gx[g] <= 0.0:
                    ok = False
                else:
                    v += a * math.log(gx[g])
            if b > 0:
                if gy[g] <= 0.0:
                    ok = False
                else:
                    v += b * math.log(gy[g])
            if not ok:
                lw[g] = -1e300; continue
            v -= gx[g] * mc + gy[g] * mh
            lw[g] = v
            if v > best:
                best = v
        s0 = 0.0
        for g in range(G):
            if lw[g] <= -1e299:
                lw[g] = 0.0
            else:
                lw[g] = math.exp(lw[g] - best)
            s0 += lw[g]
        sx = 0.0; sy = 0.0
        for g in range(G):
            w = lw[g] / s0
            acc[g] += mult[r] * w
            sx += w * gx[g]; sy += w * gy[g]
        ex_out[r] = sx; ey_out[r] = sy
        tot_mult += mult[r]
    return acc / tot_mult


def start_law(gx, gy):
    """Start on the whole stated support [0, 8]^2: 1/4 at (0, 0), 1/4 on each axis, 1/4 over the square."""
    ins = (gx <= 8.0) & (gy <= 8.0)
    w = np.zeros(gx.shape[0])
    sq = ins & (gx > 0) & (gy > 0)
    ax = ins & (gx == 0) & (gy > 0)
    ay = ins & (gy == 0) & (gx > 0)
    w[sq] = 0.25 / sq.sum(); w[ax] += 0.25 / ax.sum(); w[ay] += 0.25 / ay.sum()
    w[(gx == 0) & (gy == 0)] += 0.25
    return w / w.sum()


def tilt_law(gx, gy, m, theta, base=None):
    """Law on the grid points of [0, 8]^2 closest in Kullback-Leibler divergence to `base` (uniform if None) with the
    moments m = (E x, E y, E x^2, E y^2, E xy): pi ∝ base exp(theta . T), T = (x, y, x^2, y^2, xy); damped Newton on
    the convex dual from theta."""
    ins = (gx <= 8.0) & (gy <= 8.0)
    lb = np.zeros(int(ins.sum())) if base is None else np.log(np.maximum(base[ins], 1e-300))
    T = np.stack([gx, gy, gx * gx, gy * gy, gx * gy], 1)[ins]
    sc = np.array([1.0, 1.0, 4.0, 4.0, 4.0])     # scaling for conditioning
    Ts = T / sc; ms = np.asarray(m) / sc
    th = theta.copy()

    def dual(th):
        z = lb + Ts @ th; mx = z.max()
        return mx + math.log(np.exp(z - mx).sum()) - th @ ms

    f = dual(th)
    for _ in range(60):
        z = lb + Ts @ th; w = np.exp(z - z.max()); w /= w.sum()
        mu = w @ Ts; grad = mu - ms
        if np.abs(grad).max() < 1e-10:
            break
        H = (Ts - mu).T @ ((Ts - mu) * w[:, None]) + 1e-10 * np.eye(5)
        step = np.linalg.solve(H, grad)
        a = 1.0
        while a > 1e-6:
            fn = dual(th - a * step)
            if fn <= f - 1e-4 * a * (grad @ step):
                break
            a *= 0.5
        th = th - a * step; f = fn
    z = lb + Ts @ th; w = np.exp(z - z.max()); w /= w.sum()
    pi = np.zeros(gx.shape[0]); pi[ins] = w
    return pi, th


def kcdf_vec(s, c, g, d):
    """kcdf for an array of delays."""
    z = (1.0 - (1.0 + (np.clip(s, d, LAG) - d) / c) ** (-g)) / (1.0 - (1.0 + (LAG - d) / c) ** (-g))
    return np.where(s <= d, 0.0, np.where(s >= LAG, 1.0, z))


def count_moments(t, sp, lab, parent, tail, kc, kg, cut, hi=LAG):
    """(Var x, Var y, corr) from the factorial moments of each call's imputed conspecific and heterospecific response
    counts, using only responses later than `cut` seconds (outside the co-evoked window, where co-evoked calls and
    early responses are confounded); each call's exposure is its kernel mass beyond `cut` within the record."""
    n = t.shape[0]
    rs = np.nonzero(lab == 2)[0]; pr = parent[rs]
    lg = t[rs] - t[pr]
    keep = (lg > cut) & (lg <= hi)
    same = sp[rs] == sp[pr]
    nc = np.bincount(pr[keep & same], minlength=n).astype(float)
    nh = np.bincount(pr[keep & ~same], minlength=n).astype(float)
    wc = np.empty(n); wh = np.empty(n)
    for j in range(NS):
        cj = np.nonzero(sp == j)[0]
        tc = np.minimum(tail[cj], hi)
        fc = kcdf_vec(tc, kc[j], kg[j], DCON)
        fh = kcdf_vec(tc, kc[j], kg[j], DHET)
        wc[cj] = np.maximum(fc - kcdf(cut, kc[j], kg[j], DCON), 0.0)
        wh[cj] = np.maximum(fh - kcdf(cut, kc[j], kg[j], DHET), 0.0)
    dc = np.bincount(sp, weights=nc, minlength=NS) / np.bincount(sp, weights=wc, minlength=NS)
    dh = np.bincount(sp, weights=nh, minlength=NS) / np.bincount(sp, weights=wh, minlength=NS)
    Mc = dc[sp] * wc; Mh = dh[sp] * wh
    vx = float(np.sum(nc * (nc - 1.0)) / np.sum(Mc * Mc)) - 1.0
    vy = float(np.sum(nh * (nh - 1.0)) / np.sum(Mh * Mh)) - 1.0
    cr = (float(np.sum(nc * nh) / np.sum(Mc * Mh)) - 1.0) / math.sqrt(max(vx * vy, 1e-12))
    return vx, vy, cr


def law_summary(pi, gx, gy):
    mx, my = pi @ gx, pi @ gy
    vx = pi @ gx ** 2 / mx ** 2 - 1.0
    vy = pi @ gy ** 2 / my ** 2 - 1.0
    cxy = pi @ (gx * gy) / (mx * my) - 1.0
    return mx, my, vx, vy, cxy / math.sqrt(max(vx * vy, 1e-12))


def fit(data_dir, sweeps=SWEEPS, seed=0, time_budget=TIME_BUDGET, law0=None, project=None, init=None, level_fixed=False):
    t_begin = time.time()
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(os.path.join(data_dir, "calls.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0
    sp = ev["species"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, sp = t[o], sp[o]
    n = t.shape[0]; T = t1 - t0
    nst = int(math.ceil(T / STEP))
    stp = np.minimum((t / STEP).astype(np.int64), nst - 1)
    hbin = ((((t + t0) % DAY) / (DAY / NBIN)).astype(np.int64)) % NBIN
    hb_step = (((((np.arange(nst) + 0.5) * STEP + t0) % DAY) / (DAY / NBIN)).astype(np.int64)) % NBIN
    tail = T - t
    late = np.nonzero(tail < LAG)[0]
    start, par, gap = candidate_parents(t)
    counts = np.bincount(sp, minlength=NS).astype(float)

    gx = np.repeat(SG, SG.size); gy = np.tile(SG, SG.size)
    pi = start_law(gx, gy) if law0 is None else law0(gx, gy)
    A = np.full((NS, NS), 0.1); kc = np.full(NS, 6.0); kg = np.full(NS, 1.0)
    pcl = np.r_[0.8, np.full(NFMAX, 0.2 / NFMAX)]
    qmix = np.full((NS, NS), 1.0 / NS); hdel = np.full(NH, 1.0 / NH)
    phi = np.repeat((0.6 * counts / T)[:, None], NBIN, 1)
    lgrid = np.linspace(-LOGSPAN, LOGSPAN, NLEV); Lv = np.exp(lgrid)
    sig = 0.5; pj = 1.0 - math.exp(-STEP / 1800.0); pdr = 0.01
    lab = np.zeros(n, np.int64); parent = np.full(n, -1, np.int64)
    nfol = np.zeros(n, np.int64); ncon = np.zeros(n, np.int64); nhet = np.zeros(n, np.int64)
    lev = np.zeros((NS, nst), np.int64)
    presp = np.zeros(n)
    hw = (WIN - WLO) / NH
    if init is not None:                 # development diagnostic only: start from a given latent structure
        lab[:] = init["lab"]; parent[:] = init["parent"]
        rs0 = lab == 2; fo0 = lab == 1
        np.add.at(nfol, parent[fo0], 1)
        same = sp[rs0] == sp[parent[rs0]]
        np.add.at(ncon, parent[rs0][same], 1); np.add.at(nhet, parent[rs0][~same], 1)
        A = np.asarray(init["A"], float).copy(); kc = np.asarray(init["c"], float).copy()
        kg = np.asarray(init["g"], float).copy()
        ix = np.clip(np.rint(init["x"] / (SG[1] - SG[0])).astype(np.int64), 0, SG.size - 1)
        iy = np.clip(np.rint(init["y"] / (SG[1] - SG[0])).astype(np.int64), 0, SG.size - 1)
        pi = np.bincount(ix * SG.size + iy, minlength=gx.size) + 1e-9; pi = pi / pi.sum()
        exo0 = lab == 0
        h0 = np.bincount(nfol[exo0], minlength=NFMAX + 1)[:NFMAX + 1].astype(float) + 0.5; pcl = h0 / h0.sum()
        num = np.zeros((NS, NBIN)); np.add.at(num, (sp[exo0], hbin[exo0]), 1.0)
        phi = np.maximum(num / (T / NBIN), 1e-12)
    trace = []
    pool = []
    theta = np.zeros(5)
    for it in range(sweeps):
        prior = np.exp(-0.5 * (lgrid / sig) ** 2); prior /= prior.sum()
        if level_fixed:                  # development diagnostic only
            lev[:] = NLEV // 2; nstay, ndrift, njump, ssq = 1.0 * nst, 0.0, 1.0 * NS, 0.0
        else:
            nstay, ndrift, njump, ssq = level_ffbs(sp, stp, lab == 0, phi, hb_step, nst, lgrid, prior, pj, pdr,
                                                   rng.uniform(size=(NS, nst, 2)), lev)
        lpi = np.log(np.maximum(pi, 1e-300))
        het = A.sum(0) - np.diag(A)
        Tc = np.zeros((NS, NTAB, NTAB)); Th = np.zeros((NS, NTAB, NTAB))
        for j in range(NS):
            for a in range(NTAB):
                for b in range(NTAB):
                    Tc[j, a, b], Th[j, a, b] = pair_post_mean(lpi, gx, gy, a, b, A[j, j], het[j])
        sweep(sp, stp, hbin, start, par, gap, Lv, lev, phi, A, kc, kg, pcl, qmix, hdel, lab, parent, nfol, ncon,
              nhet, rng.uniform(size=n), presp, Tc, Th, tail, lpi, gx, gy)
        # ---------------- M-step
        tot_moves = nstay + ndrift + njump - NS
        pj = min(max((njump - NS) / max(tot_moves, 1.0), 1e-6), 0.5)
        pdr = min(max(ndrift / max(tot_moves, 1.0), 1e-6), 0.5)
        sig = float(math.sqrt(ssq / max(njump, 1.0)))
        exo = lab == 0
        num = np.zeros((NS, NBIN)); np.add.at(num, (sp[exo], hbin[exo]), 1.0)
        den = np.zeros((NS, NBIN))
        for i in range(NS):
            np.add.at(den[i], hb_step, Lv[lev[i]] * STEP)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        # salience law and posterior means (calls grouped by species and counts; late calls individually)
        fcon = np.ones(n); fhet = np.ones(n)
        fcon[late] = [kcdf(tail[l], kc[sp[l]], kg[sp[l]], DCON) for l in late]
        fhet[late] = [kcdf(tail[l], kc[sp[l]], kg[sp[l]], DHET) for l in late]
        mc = np.diag(A)[sp] * fcon; mh = het[sp] * fhet
        cc = np.minimum(ncon, 999); hh = np.minimum(nhet, 999)
        key = np.where(tail >= LAG, (sp * 1000 + cc) * 1000 + hh, -(1 + (np.arange(n) * 1000 + cc) * 1000 + hh))
        uk, inv, mult = np.unique(key, return_inverse=True, return_counts=True)
        rep = np.zeros(uk.size, np.int64); rep[inv] = np.arange(n)
        # Monte Carlo EM M-step of the law: the counts of the last POOL sweeps (imputations) are pooled
        pool.append((uk, mult.astype(float)))
        if len(pool) > POOL:
            pool.pop(0)
        uq, iq = np.unique(np.concatenate([q[0] for q in pool]), return_inverse=True)
        mq = np.bincount(iq, weights=np.concatenate([q[1] for q in pool])) / len(pool)
        pos = uq >= 0; v = np.where(pos, uq, -uq - 1)
        aq = (v // 1000) % 1000; bq = v % 1000; who = v // 1000000
        lq = np.where(pos, 0, who)
        spq = np.where(pos, who, sp[lq])
        mcq = np.diag(A)[spq] * np.where(pos, 1.0, fcon[lq]); mhq = het[spq] * np.where(pos, 1.0, fhet[lq])
        tmpx = np.empty(uq.size); tmpy = np.empty(uq.size)
        if LAW_MODE in ("tilt", "hybrid") and project is None:
            # moment step: factorial moments of the imputed counts -> maximum-entropy law with those moments
            vx0, vy0, cr0 = count_moments(t, sp, lab, parent, tail, kc, kg, MCUT, MHI)
            vx0 = min(max(vx0, 0.02), 6.0); vy0 = min(max(vy0, 0.02), 6.0); cr0 = min(max(cr0, -0.97), 0.97)
            mom = (1.0, 1.0, 1.0 + vx0, 1.0 + vy0, 1.0 + cr0 * math.sqrt(vx0 * vy0))
            if LAW_MODE == "hybrid":     # EM of the grid law for its shape, then the moments of the counts
                for _ in range(LAW_INNER):
                    pi = law_step(np.log(np.maximum(pi, 1e-300)), gx, gy, aq, bq, mcq, mhq, mq, tmpx, tmpy)
                pi, _th = tilt_law(gx, gy, mom, np.zeros(5), base=pi)
            else:
                pi, theta = tilt_law(gx, gy, mom, theta)
        else:
            for _ in range(LAW_INNER):   # EM of the mixing law on the pooled counts
                pi = law_step(np.log(np.maximum(pi, 1e-300)), gx, gy, aq, bq, mcq, mhq, mq, tmpx, tmpy)
                if project is not None:  # restricted laws (negative controls only)
                    pi = project(pi)
        exg = np.empty(uk.size); eyg = np.empty(uk.size)
        law_step(np.log(np.maximum(pi, 1e-300)), gx, gy, ncon[rep], nhet[rep], mc[rep], mh[rep],
                 mult.astype(float), exg, eyg)       # posterior means of this sweep's calls under the new law
        ex = exg[inv]; ey = eyg[inv]
        # kernel (profile likelihood per evoking species)
        rs = lab == 2
        pr = parent[rs]; lagr = t[rs] - t[pr]
        for j in range(NS):
            sel = sp[pr] == j
            if sel.sum() < 5:
                continue
            cj = sp == j
            dg = np.where(sp[rs][sel] == j, DCON, DHET)
            res = minimize(kernel_negll, np.log([kc[j], kg[j]]),
                           args=(lagr[sel], dg, tail[cj], A[j, j] * ex[cj], het[j] * ey[cj]), method="L-BFGS-B",
                           bounds=[(math.log(CLO), math.log(CHI)), (math.log(GLO), math.log(GHI))],
                           options={"maxiter": 30})
            kc[j], kg[j] = np.exp(res.x)
        fcon = np.ones(n); fhet = np.ones(n)
        fcon[late] = [kcdf(tail[l], kc[sp[l]], kg[sp[l]], DCON) for l in late]
        fhet[late] = [kcdf(tail[l], kc[sp[l]], kg[sp[l]], DHET) for l in late]
        expo_c = np.bincount(sp, weights=ex * fcon, minlength=NS)
        expo_h = np.bincount(sp, weights=ey * fhet, minlength=NS)
        cnt = np.zeros((NS, NS)); np.add.at(cnt, (sp[rs], sp[pr]), 1.0)
        A = np.empty((NS, NS))
        for j in range(NS):
            for i in range(NS):
                A[i, j] = cnt[i, j] / max(expo_c[j] if i == j else expo_h[j], 1e-12)
        fo = lab == 1; pf = parent[fo]
        hist = np.bincount(nfol[exo], minlength=NFMAX + 1)[:NFMAX + 1].astype(float) + 0.5
        pcl = hist / hist.sum()
        qc = np.zeros((NS, NS)); np.add.at(qc, (sp[pf], sp[fo]), 1.0); qc += 0.5
        qmix = qc / qc.sum(1, keepdims=True)
        hbn = np.bincount(np.clip(((t[fo] - t[pf] - WLO) / hw).astype(np.int64), 0, NH - 1), minlength=NH).astype(float) + 0.5
        hdel = hbn / hbn.sum()
        mx, my, vx, vy, cr = law_summary(pi, gx, gy)
        Arep = A * my; Arep[np.diag_indices(NS)] = np.diag(A) * mx
        # factorial moments of this sweep's imputed counts (unbiased given the labels; no law involved)
        mvx, mvy, mcr = count_moments(t, sp, lab, parent, tail, kc, kg, MCUT, MHI)
        trace.append((Arep, np.bincount(sp, weights=presp, minlength=NS) / counts, vx, vy, cr, mvx, mvy, mcr))
        if time.time() - t_begin > time_budget and it >= 99:
            break
    half = trace[len(trace) // 2:]
    Am = sum(x[0] for x in half) / len(half)
    fm = sum(x[1] for x in half) / len(half)
    o = 5 if REPORT == "moments" else 2
    vxm = float(np.mean([x[o] for x in half])); vym = float(np.mean([x[o + 1] for x in half]))
    crm = float(np.mean([x[o + 2] for x in half]))
    return dict(A=Am, f=fm, V=[vxm, vym], corr=crm, sweeps_done=len(trace), trace_law=[x[2:] for x in trace], c=kc.round(2).tolist(),
                gamma=kg.round(3).tolist(), pcl=pcl.round(3).tolist(), sig=round(sig, 3), pj=pj, pdr=pdr,
                seconds=round(time.time() - t_begin, 1))


def estimate(data_dir, **kw):
    r = fit(data_dir, **kw)
    A = np.where(r["A"] < 1e-4, 0.0, r["A"])
    f = np.clip(r["f"], 0.0, 1.0)
    return {"response_matrix": [[float(v) for v in row] for row in A.round(6)],
            "response_fraction": [float(v) for v in f.round(6)],
            "salience_variance": [float(round(max(v, 0.0), 6)) for v in r["V"]],
            "salience_correlation": float(round(min(max(r["corr"], -1.0), 1.0), 6))}, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out, _ = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)
