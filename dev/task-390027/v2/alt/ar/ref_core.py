"""Reference estimator for common-shock-contagion (task 390027).

Model (the stated one; its unstated parts made flexible)
  * Roles. Every trade is the primary (first) trade of a decision or a follow-on trade of an earlier primary trade
    within 2 s. Every primary trade may lead follow-on trades; their number law p_n (n = 0..15, unrestricted), their
    delay histogram h (8 bins on (0, 2] s) and the stated instrument law (the primary trade's instrument with one
    probability, otherwise either other instrument equally) are free and shared by every kind of decision. Follow-on
    trades lead nothing.
  * Causes of a decision: background (exogenous; Cox process L_i(t) phi_i(hour), phi a 24-bin daily profile, L_i a
    hidden level modelled as a Markov jump process on a 41-point log grid: each 60-s step keeps the value with
    probability 1 - p or redraws it from a log-normal prior; p and the log-sd estimated), common shock (exogenous;
    a member of a shock cluster), or evoked by an earlier trade of instrument j at rate B[i][j] g_j(s), g_j the stated
    truncated power law (2 <= c_j <= 20 s, 0.4 <= gamma_j <= 0.9, support [0, 600] s).
  * Common shocks. A shock cluster is a set of >= 2 primary trades on distinct instruments within W = 5 s. Clusters
    form a Cox cluster process: density nu(t) pi(S) I(C) per cluster, S its instrument set, pi a free law on the four
    sets of >= 2 instruments, I(C) = int prod_m d_{i_m}(t_m - tau) d tau with the trigger time tau integrated out and
    one lag histogram d_i per instrument (10 bins on [0, W]; the lags are independent with instrument-specific laws).
    Only lag differences are identified, so a common shift of the d_i is a nuisance. The trigger rate
    nu(t) = nu0 V(t), V a Markov jump process on the 41-point grid (each 60-s step keeps the value with probability
    1 - p_V or redraws it from a FREE law on the grid; p_V and that law estimated), sampled by forward filtering /
    backward sampling from the cluster times (earliest member), mean of V normalised to 1; nu0, pi, d_i estimated.
  * Causes are inherited: all trades of an evoked decision are endogenous, all trades of background and shock
    decisions exogenous.

Fit: stochastic EM (Celeux and Diebolt 1985). Each sweep: (1) the level paths by forward filtering / backward
sampling from the background primary trades; (2) a Gibbs pass in time order over the latent label of every trade:
background primary, follow-on of an earlier primary within 2 s (Janossy ratio (n + 1) p_{n+1} / p_n), evoked by an
earlier trade within 600 s, joining an existing shock cluster (weight pi(S + i) I(C + k) / (pi(S) I(C))), or forming
a new shock pair with a background primary l of another instrument within W (weight nu(t_k) pi({i, j}) I({k, l}) /
(L_j phi_j)(t_l): l leaves the background); a trade leaving a pair returns its partner to the background, so the
move set is symmetric; (3) M-step: B by counting children (plus half a pseudo-child per entry) over the parents'
kernel mass (exact truncated likelihood with end-of-record censoring), (c_j, gamma_j) by maximum likelihood within
the stated ranges, p_n, the stay probability, h, the profile, the level parameters, the trigger-rate path and its
parameters, and pi, d_i (tau of each cluster drawn from its conditional). 300 sweeps, fixed seed (deterministic); estimates averaged over the second half.

Reported: response_matrix = B; reflexivity = spectral radius of B (I + C), C[k][j] = E[n] q[j][k] (the decision-level
next-generation matrix); endogenous_fraction and shock_fraction = average probabilities that a trade belongs to an
evoked / a shock decision (Rao-Blackwellised over the label choice).

Control switches (negative controls, solution/evidence/): --nonews (no common shocks: bursts and level only), --thresh X
(no shock sampling: every greedy pair of different-instrument trades within X s is fixed as a shock pair), --nolevel
(no activity level), --noburst (no bursts), --noinherit (follow-on trades of evoked decisions scored exogenous),
--pooledlag (one lag law for every instrument), --constnu (constant trigger rate).

usage: python3 estimate.py --data-dir DIR --output FILE.json [--diag FILE.json]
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

NI = 3                  # instruments
HORIZON = 600.0         # support of the delay density (s)
DAY_S = 86400.0
STEP_S = 60.0           # level grid step (s)
NBIN = 24               # daily profile bins
NGRID = 41              # level values
LOG_SPAN = 3.0
WIN = 2.0               # follow-on window (s)
NH = 8                  # follow-on delay histogram bins
NCAP = 15               # largest number of follow-on trades of one decision
SHOCK_W = 5.0           # window of the decisions of one common shock (s)
ND = 10                 # shock lag histogram bins
EPS_T = 0.0015          # millisecond-rounding slack on the shock window (s)
C_BOUNDS = (2.0, 20.0)
G_BOUNDS = (0.4, 0.9)
MAXCAND = 8192
POOLED_LAG = False
PSEUDO = 0.5            # pseudo-children per response entry (update_responses)


# ---------------------------------------------------------------- delay density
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
    """out[l] = mass of trade l's delay density that falls inside the record (room = end - time)."""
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
    """CSR list of the earlier trades within HORIZON of every trade: start[k]..start[k+1] index into (src, gap)."""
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


# ---------------------------------------------------------------- activity level
@njit(cache=False)
def sample_level(inst, slot, exo, prof, slot_bin, nslot, vals, prior, pj, u_jump, u_pick, state, active):
    """Forward filtering / backward sampling of each instrument's level path from its background primary trades.
    Returns (number of redraws, sum of squared log values over redraws, number of redraws incl. the start)."""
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


@njit(cache=False)
def sample_path(cnt, ex, vals, prior, pj, u_jump, u_pick, state, used):
    """FFBS of one jump-process path on the value grid: counts cnt[s] in slot s, Poisson mean vals[q] * ex[s]; each
    step keeps the value with probability 1 - pj or redraws it from prior. used[q] counts the values drawn at the
    start and at every redraw. Returns the number of redraws."""
    nq = vals.shape[0]; ns = cnt.shape[0]
    lv = np.log(vals)
    fw = np.zeros((ns, nq))
    for s in range(ns):
        top = -1e300
        for q in range(nq):
            v = cnt[s] * lv[q] - vals[q] * ex[s]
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
    for s in range(1, ns):
        z = 0.0
        for q in range(nq):
            fw[s, q] *= (1.0 - pj) * fw[s - 1, q] + pj * prior[q]; z += fw[s, q]
        for q in range(nq):
            fw[s, q] /= z
    cur = nq - 1; acc = 0.0
    for q in range(nq):
        acc += fw[ns - 1, q]
        if u_pick[ns - 1] <= acc:
            cur = q; break
    state[ns - 1] = cur
    redraw = 0.0
    for s in range(ns - 2, -1, -1):
        keep = (1.0 - pj) * fw[s, cur]
        jump = pj * prior[cur]
        if u_jump[s] < jump / (jump + keep):
            redraw += 1.0; used[cur] += 1.0
            acc = 0.0; nxt = nq - 1
            for q in range(nq):
                acc += fw[s, q]
                if u_pick[s] <= acc:
                    nxt = q; break
            cur = nxt
        state[s] = cur
    used[state[0]] += 1.0
    return redraw


# ---------------------------------------------------------------- common-shock clusters
@njit(cache=False)
def clus_integral(ts, ti, m, dh, u):
    """int prod_{a<m} d(ts[a] - tau) d tau for the histogram lag density dh (ND bins on [0, SHOCK_W]); with u >= 0
    also a draw of tau from the normalised integrand (piecewise constant in tau)."""
    bw = SHOCK_W / ND
    lo = -1e300; hi = 1e300
    for a in range(m):
        if ts[a] - SHOCK_W > lo:
            lo = ts[a] - SHOCK_W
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
            v *= dh[ti[a], b] / bw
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
    """Instrument set (bit mask, >= 2 members) -> index: {0,1} 0, {0,2} 1, {1,2} 2, {0,1,2} 3; -1 otherwise."""
    if mask == 3:
        return 0
    if mask == 5:
        return 1
    if mask == 6:
        return 2
    if mask == 7:
        return 3
    return -1


# ---------------------------------------------------------------- latent labels
@njit(cache=False)
def sweep_roles(t, inst, slot, hbin, start, src, gap, vals, state, prof, B, mass, cpar, gpar, pn, q, h,
                lab, par, nfo, u, pendo, pshock, bursts, inherit, news, nu, pis, dh, clu, cmem, cfree, nfree, fixed):
    """One Gibbs pass in time order. lab: 0 background primary, 1 follow-on, 2 evoked primary, 3 shock primary;
    par: the primary trade (follow-on) or the evoking trade (evoked primary); nfo[k]: follow-on trades of primary k;
    clu[k] / cmem[c, i]: shock cluster of k / member of cluster c on instrument i (-1 none); cfree[:nfree[0]] free
    cluster ids. pendo[k], pshock[k]: probability that trade k belongs to an evoked / a shock decision. fixed[k]:
    the label of k is held (threshold control)."""
    n = inst.shape[0]; bw = WIN / NH
    jan = np.zeros(NCAP + 1)
    for m in range(NCAP):
        jan[m] = (m + 1) * pn[m + 1] / max(pn[m], 1e-300)
    w = np.zeros(MAXCAND); kd = np.zeros(MAXCAND, np.int64); who = np.zeros(MAXCAND, np.int64)
    ts = np.zeros(NI + 1); ti = np.zeros(NI + 1, np.int64)
    lo_w = 0; hi_w = 0
    for k in range(n):
        if fixed[k]:
            pendo[k] = 0.0; pshock[k] = 1.0
            continue
        leads = nfo[k] > 0                      # a trade with follow-on trades stays a primary trade
        i = inst[k]
        if lab[k] == 1:
            nfo[par[k]] -= 1
        elif lab[k] == 3:
            c = clu[k]; cmem[c, i] = -1; clu[k] = -1
            cnt = 0; other = -1
            for a in range(NI):
                if cmem[c, a] >= 0:
                    cnt += 1; other = cmem[c, a]
            if cnt == 1:                        # the partner of a dissolved pair returns to the background
                lab[other] = 0; clu[other] = -1; cmem[c, inst[other]] = -1
                cfree[nfree[0]] = c; nfree[0] += 1
        w[0] = vals[state[i, slot[k]]] * prof[i, hbin[k]] * pn[0]; kd[0] = 0; who[0] = -1
        tot = w[0]; endo = 0.0; shk = 0.0; m = 1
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
                if lab[l] == 3:
                    shk += v
                m += 1
        if news:
            while t[k] - t[lo_w] > SHOCK_W + EPS_T:
                lo_w += 1
            if hi_w < k:
                hi_w = k
            while hi_w + 1 < n and t[hi_w + 1] - t[k] <= SHOCK_W + EPS_T:
                hi_w += 1
            seen0 = -1; seen1 = -1
            for l in range(lo_w, hi_w + 1):
                if l == k or inst[l] == i or fixed[l]:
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
                            ts[mm] = t[cmem[c, a]]; ti[mm] = a; mm += 1; mask |= 1 << a
                    i0, _ = clus_integral(ts, ti, mm, dh, -1.0)
                    ts[mm] = t[k]; ti[mm] = i
                    i1, _ = clus_integral(ts, ti, mm + 1, dh, -1.0)
                    if i0 <= 0.0 or i1 <= 0.0:
                        continue
                    v = pis[subset_code(mask | (1 << i))] / pis[subset_code(mask)] * i1 / i0 * pn[0]
                    w[m] = v; kd[m] = 3; who[m] = c; tot += v; shk += v; m += 1
                elif lab[l] == 0:
                    ts[0] = t[l]; ts[1] = t[k]; ti[0] = inst[l]; ti[1] = i
                    i1, _ = clus_integral(ts, ti, 2, dh, -1.0)
                    if i1 <= 0.0:
                        continue
                    bgl = vals[state[inst[l], slot[l]]] * prof[inst[l], hbin[l]]
                    v = nu[slot[k]] * pis[subset_code((1 << i) | (1 << inst[l]))] * i1 / max(bgl, 1e-300) * pn[0]
                    w[m] = v; kd[m] = 4; who[m] = l; tot += v; shk += v; m += 1
        pendo[k] = endo / tot; pshock[k] = shk / tot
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
def shock_stats(t, cmem, dh, u):
    """Clusters per instrument set, number of clusters, lag histogram counts from conditional tau draws."""
    sub = np.zeros(4); hist = np.zeros((NI, ND)); ncl = 0
    ts = np.zeros(NI); ti = np.zeros(NI, np.int64)
    anchor = np.zeros(cmem.shape[0])
    bw = SHOCK_W / ND
    for c in range(cmem.shape[0]):
        mm = 0; mask = 0
        for a in range(NI):
            if cmem[c, a] >= 0:
                ts[mm] = t[cmem[c, a]]; ti[mm] = a; mm += 1; mask |= 1 << a
        if mm < 2:
            continue
        anchor[ncl] = min(ts[0], ts[1]) if mm == 2 else min(ts[0], min(ts[1], ts[2]))
        ncl += 1
        sub[subset_code(mask)] += 1.0
        _, tau = clus_integral(ts, ti, mm, dh, u[c])
        for a in range(mm):
            b = int((ts[a] - tau) / bw)
            if b >= 0 and b < ND:
                hist[ti[a], b] += 1.0
    return sub, ncl, hist, anchor[:ncl]


def thresh_pairs(t, inst, X):
    """Threshold control: greedy pairs of different-instrument trades within X s, in time order."""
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


# ---------------------------------------------------------------- M-step pieces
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


def update_responses(inst, lab, par, mass):
    """Children over the parents' kernel mass, with half a pseudo-child per entry (PSEUDO): an entry estimated at
    exactly 0 would be an absorbing state of the stochastic EM; the pseudo-count moves a true zero by at most
    0.5 / (kernel mass of the parents), below 2e-4 here."""
    ev = np.flatnonzero(lab == 2)
    cB = np.zeros((NI, NI)); np.add.at(cB, (inst[ev], inst[par[ev]]), 1.0); cB += PSEUDO
    mB = np.bincount(inst, weights=mass, minlength=NI)
    return cB / np.maximum(mB, 1e-12)[None, :]


def update_bursts(t, inst, lab, par, nfo):
    fo = np.flatnonzero(lab == 1); lead = par[fo]
    hist = np.bincount(nfo[lab != 1], minlength=NCAP + 1)[:NCAP + 1].astype(float) + 0.5
    same = float((inst[lead] == inst[fo]).sum()); stay = (same + 0.5) / (len(fo) + 1.0)
    qq = np.full((NI, NI), (1.0 - stay) / 2.0); np.fill_diagonal(qq, stay)   # the stated follow-on instrument law
    hc = np.bincount(np.minimum(((t[fo] - t[lead]) / (WIN / NH)).astype(int), NH - 1), minlength=NH).astype(float) + 0.5
    return hist / hist.sum(), qq, hc / hc.sum()


def update_profile(inst, hbin, lab, vals, state, slot_bin):
    num = np.zeros((NI, NBIN)); ex = lab == 0
    np.add.at(num, (inst[ex], hbin[ex]), 1.0)
    den = np.zeros((NI, NBIN))
    for i in range(NI):
        np.add.at(den[i], slot_bin, vals[state[i]] * STEP_S)
    return np.maximum(num / np.maximum(den, 1e-12), 1e-12)


def spectral_radius(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


# ---------------------------------------------------------------- driver
def fit(data_dir, sweeps=300, seed=0, level=True, news=True, bursts=True, inherit=True, thresh=0.0, trigrate=True):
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
    pendo = np.zeros(n); pshock = np.zeros(n); mass = np.zeros(n)
    ncap = n // 2 + 1
    clu = np.full(n, -1, np.int64); cmem = np.full((ncap, NI), -1, np.int64)
    cfree = np.arange(ncap - 1, -1, -1).astype(np.int64); nfree = np.array([ncap], np.int64)
    nu = 0.2 * per_inst.sum() / span / NI; pis = np.full(4, 0.25); dh = np.full((NI, ND), 1.0 / ND)
    sample_news = news and thresh <= 0.0
    vstate = np.full(nslot, NGRID // 2, np.int64)          # trigger-rate path: nu0 * vals[vstate]
    vprior = np.exp(-0.5 * (np.log(vals) / 1.0) ** 2); vprior /= vprior.sum(); pjv = 1.0 - np.exp(-STEP_S / 600.0)
    nut = np.full(nslot, nu)
    if thresh > 0.0:
        for (k, l) in thresh_pairs(t, inst, thresh):
            lab[k] = lab[l] = 3
    fixed = lab == 3

    keep_from = sweeps // 2
    sums = {"B": np.zeros((NI, NI)), "C": np.zeros((NI, NI)), "f": np.zeros(NI), "s": np.zeros(NI), "nu": 0.0,
            "pis": np.zeros(4)}
    kept = 0
    for sw in range(sweeps):
        prior = np.exp(-0.5 * (np.log(vals) / lsd) ** 2); prior /= prior.sum()
        redraw, sq, nd = sample_level(inst, slot, lab == 0, prof, slot_bin, nslot, vals, prior, pj,
                                      rng.uniform(size=(NI, nslot)), rng.uniform(size=(NI, nslot)), state, level)
        kernel_mass(inst, room, cpar, gpar, mass)
        sweep_roles(t, inst, slot, hbin, start, src, gap, vals, state, prof, B, mass, cpar, gpar, pn, q, h,
                    lab, par, nfo, rng.uniform(size=n), pendo, pshock, bursts, inherit, sample_news, nut, pis, dh,
                    clu, cmem, cfree, nfree, fixed)
        if level:
            lsd = float(np.sqrt(sq / nd)); pj = min(max(redraw / ((nslot - 1) * NI), 1e-6), 0.5)
        prof = update_profile(inst, hbin, lab, vals, state, slot_bin)
        update_kernel(t, inst, lab, par, room, cpar, gpar)
        kernel_mass(inst, room, cpar, gpar, mass)
        B = update_responses(inst, lab, par, mass)
        pn, q, h = update_bursts(t, inst, lab, par, nfo)
        if sample_news:
            sub, ncl, hist, anchor = shock_stats(t, cmem, dh, rng.uniform(size=ncap))
            nu = max(ncl, 1) / span
            if trigrate:
                ca = np.bincount(np.clip((anchor / STEP_S).astype(np.int64), 0, nslot - 1), minlength=nslot).astype(float)
                used = np.zeros(NGRID)
                rd = sample_path(ca, np.full(nslot, nu * STEP_S), vals, vprior, pjv, rng.uniform(size=nslot),
                                 rng.uniform(size=nslot), vstate, used)
                pjv = min(max(rd / (nslot - 1), 1e-6), 0.5)
                vprior = (used + 0.1) / (used + 0.1).sum()
                rel = vals[vstate]; nut = nu * rel / rel.mean()
            else:
                nut = np.full(nslot, nu)
            pis = (sub + 0.5) / (sub + 0.5).sum()
            if POOLED_LAG:
                hist[:] = hist.sum(0)[None, :]
            dh = (hist + 0.5) / (hist + 0.5).sum(1, keepdims=True)
        if sw >= keep_from:
            sums["B"] += B
            sums["C"] += float((np.arange(NCAP + 1) * pn).sum()) * q.T
            sums["f"] += np.bincount(inst, weights=pendo, minlength=NI) / per_inst
            sums["s"] += np.bincount(inst, weights=pshock, minlength=NI) / per_inst
            sums["nu"] += nu; sums["pis"] += pis
            kept += 1
    est = {k: v / kept for k, v in sums.items()}
    Bm, C = est["B"], est["C"]
    return {"B": Bm, "C": C, "R": spectral_radius(Bm @ (np.eye(NI) + C)), "f": est["f"], "s": est["s"],
            "diag": {"c": cpar.round(3).tolist(), "gamma": gpar.round(4).tolist(), "pn": pn.round(4).tolist(),
                     "q": q.round(4).tolist(), "h": h.round(4).tolist(), "level_logsd": round(lsd, 4),
                     "level_dwell_s": round(STEP_S / pj, 1), "shock_rate": est["nu"],
                     "shock_sets": est["pis"].round(4).tolist(), "shock_lag_hist": dh.round(4).tolist(),
                     "followon_share": float((lab == 1).mean()), "C": C.round(4).tolist(), "n_trades": int(n)}}


def to_output(res):
    mat = lambda M: [[float(x) for x in row] for row in np.where(np.asarray(M) < 1e-6, 0.0, np.asarray(M)).round(6)]
    vec = lambda v: [float(x) for x in np.clip(v, 0.0, 1.0).round(6)]
    return {"response_matrix": mat(res["B"]), "reflexivity": round(float(res["R"]), 6),
            "endogenous_fraction": vec(res["f"]), "shock_fraction": vec(res["s"])}


def estimate(data_dir):
    """The deliverable's output for one data directory (default settings)."""
    return to_output(fit(data_dir))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--diag")
    ap.add_argument("--sweeps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nonews", action="store_true")
    ap.add_argument("--thresh", type=float, default=0.0)
    ap.add_argument("--nolevel", action="store_true")
    ap.add_argument("--noburst", action="store_true")
    ap.add_argument("--noinherit", action="store_true")
    ap.add_argument("--pooledlag", action="store_true")
    ap.add_argument("--constnu", action="store_true")
    a = ap.parse_args(argv)
    global POOLED_LAG
    POOLED_LAG = a.pooledlag
    t0 = time.time()
    res = fit(a.data_dir, a.sweeps, a.seed, not a.nolevel, not a.nonews, not a.noburst, not a.noinherit, a.thresh, not a.constnu)
    with open(a.output, "w") as fh:
        json.dump(to_output(res), fh, indent=1)
    if a.diag:
        d = dict(res["diag"]); d["seconds"] = round(time.time() - t0, 1)
        with open(a.diag, "w") as fh:
            json.dump(d, fh, indent=1)


if __name__ == "__main__":
    main()
