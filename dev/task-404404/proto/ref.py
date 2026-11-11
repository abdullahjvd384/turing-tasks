"""Kill-fast bench reference (task 404404): #393492-style stochastic EM (bursts, cause inheritance, hidden level)
with a latent TRUE side per decision.

Latent state: label of every trade (0 background primary, 1 follow-on of an earlier primary within 2 s, 2 evoked
primary), its parent, and the true side sd[k] of every trade (follow-on trades carry their primary's side).
Observation: recorded side = true side flipped with probability eps[instrument], independently.
Responses: a trade on j with side s evokes decisions on i at rate S[i][j] g_j on side s and O[i][j] g_j on -s.

Gibbs pass in time order over (label, side) of every trade; a trade that leads follow-on trades keeps its side in the
label move; a second pass resamples the side of every decision with follow-on trades (all its trades flip together).

Modes (controls):
  --face          sides taken at face value (eps fixed at ~0; recorded side = true side)
  --epsfix a,b,c  eps fixed at given values (threshold control feeds its estimate here)
  --thresh W      eps from discordance of same-instrument consecutive pairs within W s (all treated as burst-mates)
  --blind         side-blind SEM (pooled B = S + O), then two-stage moment split from posterior pair concordance
  --nolevel --noburst --noinherit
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


@njit(cache=False)
def child_term(i, j, rel, d, S, O, cpar, gpar):
    """log of the evocation density of a child on i at lag d from a parent on j: rel 0 same side, 1 opposite."""
    if rel == 0:
        return np.log(max(S[i, j] * kern_pdf(d, cpar[0, j], gpar[0, j]), 1e-300))
    return np.log(max(O[i, j] * kern_pdf(d, cpar[1, j], gpar[1, j]), 1e-300))


@njit(cache=False)
def add_child(c, l, sgn, inst, t, sd, cf, S, O, cpar, gpar):
    """Add (sgn = 1) or remove (sgn = -1) child c's contribution to its parent l's side factors cf[l, s]."""
    i = inst[c]; j = inst[l]; d = t[c] - t[l]
    for s in range(2):
        rel = 0 if sd[c] == s else 1
        cf[l, s] += sgn * child_term(i, j, rel, d, S, O, cpar, gpar)


@njit(cache=False)
def rebuild_cf(t, inst, lab, par, sd, cf, S, O, cpar, gpar):
    for k in range(inst.shape[0]):
        cf[k, 0] = 0.0; cf[k, 1] = 0.0
    for c in range(inst.shape[0]):
        if lab[c] == 2:
            add_child(c, par[c], 1.0, inst, t, sd, cf, S, O, cpar, gpar)


@njit(cache=False)
def sweep_roles(t, inst, ob, slot, hbin, start, src, gap, vals, state, prof, S, O, cpar, gpar, pn, q, h, eps,
                lab, par, nfo, sd, cf, u, u2, pendo, bursts, inherit, blind):
    n = inst.shape[0]; bw = WIN / NH
    jan = np.zeros(NCAP + 1)
    for m in range(NCAP):
        jan[m] = (m + 1) * pn[m + 1] / max(pn[m], 1e-300)
    w = np.zeros(MAXCAND); kd = np.zeros(MAXCAND, np.int64); who = np.zeros(MAXCAND, np.int64)
    for k in range(n):
        i = inst[k]
        if lab[k] == 1:
            nfo[par[k]] -= 1
        elif lab[k] == 2 and not blind:
            add_child(k, par[k], -1.0, inst, t, sd, cf, S, O, cpar, gpar)
        leads = nfo[k] > 0
        if blind:
            L0 = 1.0; L1 = 1.0
        elif leads:
            L0 = 1.0 if sd[k] == 0 else 0.0
            L1 = 1.0 - L0
        else:
            a0 = cf[k, 0] + np.log(eps[i] if ob[k] == 1 else 1.0 - eps[i])
            a1 = cf[k, 1] + np.log(eps[i] if ob[k] == 0 else 1.0 - eps[i])
            top = max(a0, a1)
            L0 = np.exp(a0 - top); L1 = np.exp(a1 - top)
        w[0] = vals[state[i, slot[k]]] * prof[i, hbin[k]] * pn[0] * 0.5 * (L0 + L1); kd[0] = 0; who[0] = -1
        tot = w[0]; endo = 0.0; m = 1
        for e in range(start[k], start[k + 1]):
            if m >= MAXCAND - 4:
                break
            l = src[e]; j = inst[l]
            gs = S[i, j] * kern_pdf(gap[e], cpar[0, j], gpar[0, j]) * pn[0]
            go = O[i, j] * kern_pdf(gap[e], cpar[1, j], gpar[1, j]) * pn[0]
            if blind:
                v = gs + go
            elif sd[l] == 0:
                v = gs * L0 + go * L1
            else:
                v = gs * L1 + go * L0
            w[m] = v; kd[m] = 2; who[m] = l; tot += v; endo += v; m += 1
            if bursts and (not leads) and gap[e] <= WIN and gap[e] > 0.0 and lab[l] != 1 and nfo[l] < NCAP:
                hb = min(int(gap[e] / bw), NH - 1)
                v = jan[nfo[l]] * q[j, i] * h[hb] / bw * (L0 if sd[l] == 0 else L1)
                w[m] = v; kd[m] = 1; who[m] = l; tot += v
                if inherit and lab[l] == 2:
                    endo += v
                m += 1
        pendo[k] = endo / tot
        x = u[k] * tot; acc = 0.0; pick = m - 1
        for r in range(m):
            acc += w[r]
            if x <= acc:
                pick = r; break
        kk = kd[pick]
        if kk == 1:
            l = who[pick]
            lab[k] = 1; par[k] = l; nfo[l] += 1
            if not blind:
                sd[k] = sd[l]
        else:
            if kk == 0:
                lab[k] = 0; par[k] = -1
                p0 = L0; p1 = L1
            else:
                l = who[pick]; j = inst[l]
                lab[k] = 2; par[k] = l
                gs = S[i, j] * kern_pdf(t[k] - t[l], cpar[0, j], gpar[0, j])
                go = O[i, j] * kern_pdf(t[k] - t[l], cpar[1, j], gpar[1, j])
                if sd[l] == 0:
                    p0 = gs * L0; p1 = go * L1
                else:
                    p0 = go * L0; p1 = gs * L1
            if not blind:
                sd[k] = 0 if u2[k] * (p0 + p1) < p0 else 1
                if kk == 2:
                    add_child(k, par[k], 1.0, inst, t, sd, cf, S, O, cpar, gpar)


@njit(cache=False)
def sweep_decision_sides(t, inst, ob, lab, par, nfo, sd, cf, S, O, cpar, gpar, eps, fo_start, fo_list, u):
    """Resample the side of every decision that has follow-on trades (all its trades together)."""
    n = inst.shape[0]
    for k in range(n):
        if lab[k] == 1 or nfo[k] == 0:
            continue
        a = np.zeros(2)
        for s in range(2):
            v = cf[k, s] + np.log(eps[inst[k]] if ob[k] != s else 1.0 - eps[inst[k]])
            for e in range(fo_start[k], fo_start[k + 1]):
                f = fo_list[e]
                v += cf[f, s] + np.log(eps[inst[f]] if ob[f] != s else 1.0 - eps[inst[f]])
            if lab[k] == 2:
                p = par[k]
                v += child_term(inst[k], inst[p], 0 if sd[p] == s else 1, t[k] - t[p], S, O, cpar, gpar)
            a[s] = v
        top = max(a[0], a[1])
        p0 = np.exp(a[0] - top); p1 = np.exp(a[1] - top)
        ns = 0 if u[k] * (p0 + p1) < p0 else 1
        if ns != sd[k]:
            if lab[k] == 2:
                add_child(k, par[k], -1.0, inst, t, sd, cf, S, O, cpar, gpar)
            sd[k] = ns
            for e in range(fo_start[k], fo_start[k + 1]):
                sd[fo_list[e]] = ns
            if lab[k] == 2:
                add_child(k, par[k], 1.0, inst, t, sd, cf, S, O, cpar, gpar)


def update_kernel(t, inst, lab, par, sd, room, cpar, gpar, tied):
    ev = np.flatnonzero(lab == 2)
    pa = par[ev]
    lags = t[ev] - t[pa]
    rel = (sd[ev] != sd[pa]).astype(int)
    for j in range(NI):
        for r in range(2):
            sel = (inst[pa] == j) & ((rel == r) | tied)
            if sel.sum() < 5:
                continue
            res = minimize(kernel_nll, np.log([cpar[r, j], gpar[r, j]]), args=(lags[sel], room[inst == j]),
                           method="L-BFGS-B", bounds=[tuple(np.log(C_BOUNDS)), tuple(np.log(G_BOUNDS))],
                           options={"maxiter": 30})
            cpar[r, j], gpar[r, j] = np.exp(res.x)
            if tied:
                cpar[1, j], gpar[1, j] = cpar[0, j], gpar[0, j]
                break


def update_responses(inst, lab, par, sd, massS, massO, blind):
    ev = np.flatnonzero(lab == 2)
    mS = np.maximum(np.bincount(inst, weights=massS, minlength=NI), 1e-12)[None, :]
    mO = np.maximum(np.bincount(inst, weights=massO, minlength=NI), 1e-12)[None, :]
    if blind:
        cB = np.zeros((NI, NI)); np.add.at(cB, (inst[ev], inst[par[ev]]), 1.0)
        B = (cB + PSEUDO) / mS
        return 0.5 * B, 0.5 * B
    same = sd[ev] == sd[par[ev]]
    cS = np.zeros((NI, NI)); np.add.at(cS, (inst[ev[same]], inst[par[ev[same]]]), 1.0)
    cO = np.zeros((NI, NI)); np.add.at(cO, (inst[ev[~same]], inst[par[ev[~same]]]), 1.0)
    return (cS + PSEUDO) / mS, (cO + PSEUDO) / mO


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


def thresh_eps(t, inst, ob, W):
    """eps_i from discordance of consecutive same-instrument trades within W s: d = 2 eps (1 - eps)."""
    out = np.zeros(NI)
    for i in range(NI):
        ti = t[inst == i]; oi = ob[inst == i]
        close = np.diff(ti) <= W
        d = float((oi[1:][close] != oi[:-1][close]).mean())
        out[i] = 0.5 * (1.0 - np.sqrt(max(1.0 - 2.0 * d, 0.0)))
    return out


def solve_eps_pairs(dis, tot):
    """ML-free least squares: pair (a, b) discordance = ea + eb - 2 ea eb."""
    from scipy.optimize import least_squares
    def res(e):
        r = []
        for a in range(NI):
            for b in range(NI):
                if tot[a, b] > 0:
                    r.append(np.sqrt(tot[a, b]) * (dis[a, b] / tot[a, b] - (e[a] + e[b] - 2 * e[a] * e[b])))
        return np.asarray(r)
    return least_squares(res, np.full(NI, 0.1), bounds=(0.0, 0.49)).x


def fit(data_dir, sweeps=300, seed=0, level=True, bursts=True, inherit=True, face=False, epsfix=None, blind=False,
        tied=False):
    rng = np.random.default_rng(seed)
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t_start, t_end = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t_start
    inst = tr["instrument"].to_numpy(np.int64)
    ob = (tr["side"].to_numpy() == "buy").astype(np.int64)
    o = np.argsort(t, kind="stable"); t, inst, ob = t[o], inst[o], ob[o]
    n = len(t); span = t_end - t_start
    nslot = int(span / STEP_S)
    slot = np.minimum((t / STEP_S).astype(np.int64), nslot - 1)
    hbin = (((t + t_start) % DAY_S) / 3600.0).astype(np.int64) % NBIN
    slot_bin = ((((np.arange(nslot) + 0.5) * STEP_S + t_start) % DAY_S) / 3600.0).astype(np.int64) % NBIN
    room = span - t
    start, src, gap = lag_pairs(t)
    per_inst = np.bincount(inst, minlength=NI).astype(float)

    S = np.full((NI, NI), 0.06); O = np.full((NI, NI), 0.04)
    cpar = np.full((2, NI), 6.0); gpar = np.full((2, NI), 0.6)
    pn = np.r_[0.8, np.full(NCAP, 0.2 / NCAP)]
    q = np.full((NI, NI), 1.0 / NI); h = np.full(NH, 1.0 / NH)
    prof = np.repeat((0.4 * per_inst / span)[:, None], NBIN, 1)
    lsd = 0.5; pj = 1.0 - np.exp(-STEP_S / 1800.0)
    vals = np.exp(np.linspace(-LOG_SPAN, LOG_SPAN, NGRID))
    lab = np.zeros(n, np.int64); par = np.full(n, -1, np.int64); nfo = np.zeros(n, np.int64)
    sd = ob.copy(); cf = np.zeros((n, 2))
    state = np.zeros((NI, nslot), np.int64)
    pendo = np.zeros(n); massS = np.zeros(n); massO = np.zeros(n)
    tied = tied or blind
    eps = np.full(NI, 0.1)
    if face:
        eps = np.full(NI, 1e-6)
    if epsfix is not None:
        eps = np.asarray(epsfix, float)
    fix_eps = face or epsfix is not None

    keep_from = sweeps // 2
    sums = {"S": np.zeros((NI, NI)), "O": np.zeros((NI, NI)), "C": np.zeros((NI, NI)), "f": np.zeros(NI),
            "eps": np.zeros(NI)}
    # two-stage statistics (blind mode)
    bdis = np.zeros((NI, NI)); btot = np.zeros((NI, NI)); econ = np.zeros((NI, NI)); etot = np.zeros((NI, NI))
    kept = 0
    for sw in range(sweeps):
        prior = np.exp(-0.5 * (np.log(vals) / lsd) ** 2); prior /= prior.sum()
        redraw, sq, nd = sample_level(inst, slot, lab == 0, prof, slot_bin, nslot, vals, prior, pj,
                                      rng.uniform(size=(NI, nslot)), rng.uniform(size=(NI, nslot)), state, level)
        if not blind:
            rebuild_cf(t, inst, lab, par, sd, cf, S, O, cpar, gpar)
        sweep_roles(t, inst, ob, slot, hbin, start, src, gap, vals, state, prof, S, O, cpar, gpar, pn, q, h, eps,
                    lab, par, nfo, sd, cf, rng.uniform(size=n), rng.uniform(size=n), pendo, bursts, inherit, blind)
        if not blind:
            fo = np.flatnonzero(lab == 1)
            order = np.argsort(par[fo], kind="stable"); fo = fo[order]
            fo_start = np.searchsorted(par[fo], np.arange(n + 1)).astype(np.int64)
            sweep_decision_sides(t, inst, ob, lab, par, nfo, sd, cf, S, O, cpar, gpar, eps, fo_start, fo, rng.uniform(size=n))
            if not fix_eps:
                wrong = (ob != sd).astype(float)
                eps = np.clip((np.bincount(inst, weights=wrong, minlength=NI) + 0.5) / (per_inst + 1.0), 1e-4, 0.45)
        if level:
            lsd = float(np.sqrt(sq / nd)); pj = min(max(redraw / ((nslot - 1) * NI), 1e-6), 0.5)
        prof = update_profile(inst, hbin, lab, vals, state, slot_bin)
        update_kernel(t, inst, lab, par, sd, room, cpar, gpar, tied)
        kernel_mass(inst, room, cpar[0], gpar[0], massS)
        kernel_mass(inst, room, cpar[1], gpar[1], massO)
        S, O = update_responses(inst, lab, par, sd, massS, massO, blind)
        pn, q, h = update_bursts(t, inst, lab, par, nfo)
        if sw >= keep_from:
            sums["S"] += S; sums["O"] += O
            sums["C"] += float((np.arange(NCAP + 1) * pn).sum()) * q.T
            sums["f"] += np.bincount(inst, weights=pendo, minlength=NI) / per_inst
            sums["eps"] += eps
            if blind:
                fo = np.flatnonzero(lab == 1); pa = par[fo]
                np.add.at(bdis, (inst[pa], inst[fo]), (ob[fo] != ob[pa]).astype(float))
                np.add.at(btot, (inst[pa], inst[fo]), 1.0)
                ev = np.flatnonzero(lab == 2); pa = par[ev]
                np.add.at(econ, (inst[ev], inst[pa]), (ob[ev] == ob[pa]).astype(float))
                np.add.at(etot, (inst[ev], inst[pa]), 1.0)
            kept += 1
    est = {k: v / kept for k, v in sums.items()}
    Sm, Om, C = est["S"], est["O"], est["C"]
    if blind:
        e = solve_eps_pairs(bdis, btot)
        B = Sm + Om
        phi = e[:, None] + e[None, :] - 2 * e[:, None] * e[None, :]
        a = np.clip((econ / np.maximum(etot, 1) - phi) / (1 - 2 * phi), 0.0, 1.0)
        Sm, Om = a * B, (1 - a) * B
        est["eps"] = e
    return {"S": Sm, "O": Om, "C": C, "Rimb": spectral_radius((Sm - Om) @ (np.eye(NI) + C)),
            "R": spectral_radius((Sm + Om) @ (np.eye(NI) + C)), "f": est["f"],
            "diag": {"c": cpar.round(3).tolist(), "gamma": gpar.round(4).tolist(), "eps": est["eps"].round(4).tolist(),
                     "pn": pn.round(4).tolist(), "h": h.round(4).tolist(), "level_logsd": round(lsd, 4),
                     "followon_share": float((lab == 1).mean()), "C": C.round(4).tolist(), "n_trades": int(n)}}


def to_output(res):
    mat = lambda M: [[float(x) for x in row] for row in np.where(np.asarray(M) < 1e-6, 0.0, np.asarray(M)).round(6)]
    vec = lambda v: [float(x) for x in np.clip(v, 0.0, 1.0).round(6)]
    return {"same_side_response": mat(res["S"]), "opposite_side_response": mat(res["O"]),
            "imbalance_reflexivity": round(float(res["Rimb"]), 6), "endogenous_fraction": vec(res["f"])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--diag")
    ap.add_argument("--sweeps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nolevel", action="store_true")
    ap.add_argument("--noburst", action="store_true")
    ap.add_argument("--noinherit", action="store_true")
    ap.add_argument("--face", action="store_true")
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--tied", action="store_true")
    ap.add_argument("--thresh", type=float, default=0.0)
    a = ap.parse_args(argv)
    t0 = time.time()
    epsfix = None
    if a.thresh > 0:
        tr = pd.read_csv(os.path.join(a.data_dir, "trades.csv"))
        epsfix = thresh_eps(tr["time"].to_numpy(float), tr["instrument"].to_numpy(), (tr["side"] == "buy").to_numpy(),
                            a.thresh)
    res = fit(a.data_dir, a.sweeps, a.seed, not a.nolevel, not a.noburst, not a.noinherit, a.face, epsfix, a.blind,
              a.tied)
    out = to_output(res); out["_R"] = res["R"]
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=1)
    if a.diag:
        d = dict(res["diag"]); d["seconds"] = round(time.time() - t0, 1)
        if epsfix is not None:
            d["epsfix"] = list(map(float, epsfix))
        with open(a.diag, "w") as fh:
            json.dump(d, fh, indent=1)


if __name__ == "__main__":
    main()
