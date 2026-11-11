"""Reference estimator for signed-flow-reflexivity (task 404404).

Model (the stated one; its unstated parts made flexible)
  * Roles. Every trade is the primary (first) trade of a decision or a follow-on trade of an earlier primary trade
    within 2 s. Every primary trade may lead follow-on trades; their number law p_n (n = 0..15, unrestricted), their
    instrument matrix q[j][k] (j = instrument of the primary trade) and their delay histogram h (8 bins on (0, 2] s)
    are free and shared by every decision. Follow-on trades lead nothing.
  * Sides. Every decision has a true side (buy / sell) shared by all of its trades; exogenous decisions buy or sell
    with probability 1/2. The recorded side of a trade on instrument i is wrong with probability eps_i; two
    consecutive trades of one instrument in the same 2-s snapshot frame (POLL_S) have linked errors with probability
    kap (same true side: the same error status; opposite true sides: never both wrong, the later one wrong with
    probability eps_i / (1 - eps_i) when the earlier is correct), otherwise independent (eps_i and kap estimated).
  * Causes of a decision: exogenous (Cox process L_i(t) phi_i(hour), phi a 24-bin daily profile, L_i a hidden level
    modelled as a Markov jump process on a 41-point log grid: each 60-s step keeps the value with probability 1 - p
    or redraws it from a log-normal prior; p and the log-sd estimated), or evoked by an earlier trade of instrument j
    with side s: same-side decisions on i at rate S[i][j] gS_j(d), opposite-side decisions at rate O[i][j] gO_j(d),
    gS_j and gO_j two members of the stated truncated power-law family (2 <= c <= 20 s, 0.4 <= gamma <= 0.9,
    support [0, 600] s).
  * Causes are inherited: all trades of an evoked decision are endogenous, all trades of exogenous decisions
    exogenous.

Fit: stochastic EM (Celeux and Diebolt 1985) over the latent label, parent and TRUE side of every trade. Each sweep:
(1) the level paths by forward filtering / backward sampling from the exogenous primary trades; (2) a Gibbs pass in
time order over (label, side) of every trade: exogenous primary, follow-on of an earlier primary within 2 s (Janossy
ratio (n + 1) p_{n+1} / p_n; the follow-on takes the primary's side), or evoked by an earlier trade within 600 s; the
side weight of a trade combines its recorded side through the frame links (link_prob / local_obs: the trade given its
frame predecessor and its successor given the trade; neighbours are fixed by time, not by labels), its parent (S or O and the matching delay density) and its
own evoked children (cf[k, s]: log density of k's children if k had side s); a trade that leads follow-on trades
keeps its side in this move; (3) a decision-side pass that resamples the side of every decision with follow-on
trades jointly (all its trades flip together; every link term that touches them is evaluated); (4) M-step: S and O by counting same-side / opposite-side children
(plus half a pseudo-child per entry) over the parents' kernel mass (exact truncated likelihood with end-of-record
censoring), (c, gamma) per parent instrument and response side by maximum likelihood within the stated ranges,
eps_i by the share of trades whose recorded side differs from the sampled true side (every trade's marginal error
probability), kap by maximum likelihood on a 100-point grid over the linked pairs (update_errors), p_n, q, h, the
profile, the level parameters. 300 sweeps, fixed seed (deterministic); estimates averaged over the second half.

Reported: same_side_response = S, opposite_side_response = O; imbalance_reflexivity = spectral radius of
(S - O)(I + C), C[k][j] = E[n] q[j][k]; endogenous_fraction = average probability that a trade belongs to an evoked
decision (Rao-Blackwellised over the label choice); misclassified_fraction = average over the kept sweeps of the share
of each instrument's trades whose recorded side differs from the sampled true side (eps_i).

Control switches (negative controls, solution/evidence/): --face (recorded sides taken as true, eps = 0), --thresh X
(eps fixed at the estimate from the discordance of consecutive same-instrument trades within X s, all read as
burst-mates), --blind (side-blind SEM with one pooled matrix, then a two-stage moment split: eps from posterior
burst-mate discordance, the same / opposite split from posterior parent-child concordance), --tied (one delay
density per parent instrument for both response sides), --indep (errors independent: kap fixed at 0), --nolevel (no activity level), --noburst (no bursts),
--noinherit (follow-on trades of evoked decisions scored exogenous).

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

NI = 3
HORIZON = 600.0
DAY_S = 86400.0
STEP_S = 60.0
NBIN = 24
NGRID = 41
LOG_SPAN = 3.0
WIN = 2.0
POLL_S = 2.0            # snapshot frame of the side classification (s)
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
def frame_links(t, inst):
    """prv[k] / nxt[k]: the previous / next trade of k's instrument in the same POLL_S-second snapshot frame (record
    order), -1 if none."""
    n = inst.shape[0]
    prv = np.full(n, -1, np.int64); nxt = np.full(n, -1, np.int64)
    last = np.full(NI, -1, np.int64)
    for k in range(n):
        i = inst[k]; p = last[i]
        if p >= 0 and np.floor(t[p] / POLL_S) == np.floor(t[k] / POLL_S):
            prv[k] = p; nxt[p] = k
        last[i] = k
    return prv, nxt


@njit(cache=False)
def link_prob(b, sb, sa, ob, inst, prv, eps, kap):
    """P(error status of trade b | the previous trade a = prv[b] of its frame), b with true side sb, a with sa:
    linked with probability kap (same side: same status; opposite sides: never both wrong, so b is wrong with
    probability eps / (1 - eps) when a is correct), otherwise Bernoulli(eps_i) afresh."""
    i = inst[b]
    eb = 1 if ob[b] != sb else 0
    fresh = eps[i] if eb == 1 else 1.0 - eps[i]
    a = prv[b]
    if a < 0:
        return fresh
    ea = 1 if ob[a] != sa else 0
    if sa == sb:
        lk = 1.0 if eb == ea else 0.0
    elif ea == 1:
        lk = 1.0 if eb == 0 else 0.0
    else:
        r = eps[i] / (1.0 - eps[i])
        lk = r if eb == 1 else 1.0 - r
    return kap * lk + (1.0 - kap) * fresh


@njit(cache=False)
def local_obs(k, s, ob, inst, prv, nxt, sd, eps, kap):
    """log of the observation terms that involve trade k's side s: k given its predecessor, its successor given k."""
    p = prv[k]
    v = np.log(max(link_prob(k, s, sd[p] if p >= 0 else 0, ob, inst, prv, eps, kap), 1e-300))
    x = nxt[k]
    if x >= 0:
        v += np.log(max(link_prob(x, sd[x], s, ob, inst, prv, eps, kap), 1e-300))
    return v


@njit(cache=False)
def drop_followon(k, l, fol, nfo):
    for r in range(nfo[l]):
        if fol[l, r] == k:
            fol[l, r] = fol[l, nfo[l] - 1]
            nfo[l] -= 1
            return


@njit(cache=False)
def sweep_roles(t, inst, ob, slot, hbin, start, src, gap, vals, state, prof, S, O, cpar, gpar, pn, q, h, eps, kap,
                prv, nxt, lab, par, nfo, fol, sd, cf, u, u2, pendo, bursts, inherit, blind):
    """One Gibbs pass in time order over (label, side) of every trade. lab: 0 exogenous primary, 1 follow-on,
    2 evoked primary; par: the primary trade (follow-on) or the evoking trade (evoked primary); fol[l, :nfo[l]]:
    follow-on trades of primary l; sd: true side (0 sell, 1 buy); cf[k, s]: log density of k's evoked children
    if k had side s. pendo[k]: probability that trade k belongs to an evoked decision."""
    n = inst.shape[0]; bw = WIN / NH
    jan = np.zeros(NCAP + 1)
    for m in range(NCAP):
        jan[m] = (m + 1) * pn[m + 1] / max(pn[m], 1e-300)
    w = np.zeros(MAXCAND); kd = np.zeros(MAXCAND, np.int64); who = np.zeros(MAXCAND, np.int64)
    for k in range(n):
        i = inst[k]
        if lab[k] == 1:
            drop_followon(k, par[k], fol, nfo)
        elif lab[k] == 2 and not blind:
            add_child(k, par[k], -1.0, inst, t, sd, cf, S, O, cpar, gpar)
        leads = nfo[k] > 0                      # a trade with follow-on trades stays a primary trade
        if blind:
            L0 = 1.0; L1 = 1.0
        elif leads:
            L0 = 1.0 if sd[k] == 0 else 0.0
            L1 = 1.0 - L0
        else:
            a0 = cf[k, 0] + local_obs(k, 0, ob, inst, prv, nxt, sd, eps, kap)
            a1 = cf[k, 1] + local_obs(k, 1, ob, inst, prv, nxt, sd, eps, kap)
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
            lab[k] = 1; par[k] = l; fol[l, nfo[l]] = k; nfo[l] += 1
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
def sweep_decision_sides(t, inst, ob, lab, par, nfo, fol, sd, cf, S, O, cpar, gpar, eps, kap, prv, nxt, u):
    """Resample the side of every decision that has follow-on trades (all its trades together)."""
    n = inst.shape[0]
    mem = np.empty(NCAP + 1, np.int64)
    for k in range(n):
        if lab[k] == 1 or nfo[k] == 0:
            continue
        nm = nfo[k] + 1
        mem[0] = k
        for r in range(nfo[k]):
            mem[r + 1] = fol[k, r]
        old = sd[k]
        a = np.zeros(2)
        for s in range(2):
            for r in range(nm):
                sd[mem[r]] = s
            v = 0.0
            for r in range(nm):
                b = mem[r]
                v += cf[b, s]
                p = prv[b]
                v += np.log(max(link_prob(b, s, sd[p] if p >= 0 else 0, ob, inst, prv, eps, kap), 1e-300))
                x = nxt[b]
                if x >= 0 and not (x == k or (lab[x] == 1 and par[x] == k)):
                    v += np.log(max(link_prob(x, sd[x], s, ob, inst, prv, eps, kap), 1e-300))
            if lab[k] == 2:
                p = par[k]
                v += child_term(inst[k], inst[p], 0 if sd[p] == s else 1, t[k] - t[p], S, O, cpar, gpar)
            a[s] = v
        top = max(a[0], a[1])
        p0 = np.exp(a[0] - top); p1 = np.exp(a[1] - top)
        ns = 0 if u[k] * (p0 + p1) < p0 else 1
        for r in range(nm):
            sd[mem[r]] = old
        if ns != old:
            if lab[k] == 2:
                add_child(k, par[k], -1.0, inst, t, sd, cf, S, O, cpar, gpar)
            for r in range(nm):
                sd[mem[r]] = ns
            if lab[k] == 2:
                add_child(k, par[k], 1.0, inst, t, sd, cf, S, O, cpar, gpar)


KAP_GRID = np.linspace(0.0, 0.99, 100)


def update_errors(inst, ob, sd, prv, per_inst, eps_fixed=None, kap_fixed=None):
    """Complete-data M-step of the classification errors given the sampled true sides: eps_i = share of
    instrument-i trades whose recorded side differs from the true side (every trade's marginal error probability
    is eps_i); kap by maximum likelihood on a grid over the linked pairs (trades with a predecessor in their
    frame)."""
    wrong = (ob != sd).astype(float)
    eps = np.clip((np.bincount(inst, weights=wrong, minlength=NI) + 0.5) / (per_inst + 1.0), 1e-4, 0.45)
    if eps_fixed is not None:
        eps = eps_fixed
    if kap_fixed is not None:
        return eps, kap_fixed
    b = np.flatnonzero(prv >= 0); a = prv[b]
    eb = ob[b] != sd[b]; ea = ob[a] != sd[a]; same = sd[a] == sd[b]
    e = eps[inst[b]]
    fresh = np.where(eb, e, 1.0 - e)
    r = e / (1.0 - e)
    lk = np.where(same, (eb == ea).astype(float), np.where(ea, (~eb).astype(float), np.where(eb, r, 1.0 - r)))
    ll = np.log(np.maximum(KAP_GRID[:, None] * lk[None, :] + (1.0 - KAP_GRID[:, None]) * fresh[None, :], 1e-300)).sum(1)
    return eps, float(KAP_GRID[int(np.argmax(ll))])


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
        tied=False, indep=False):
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
    prv, nxt = frame_links(t, inst)
    per_inst = np.bincount(inst, minlength=NI).astype(float)

    S = np.full((NI, NI), 0.06); O = np.full((NI, NI), 0.04)
    cpar = np.full((2, NI), 6.0); gpar = np.full((2, NI), 0.6)
    pn = np.r_[0.8, np.full(NCAP, 0.2 / NCAP)]
    q = np.full((NI, NI), 1.0 / NI); h = np.full(NH, 1.0 / NH)
    prof = np.repeat((0.4 * per_inst / span)[:, None], NBIN, 1)
    lsd = 0.5; pj = 1.0 - np.exp(-STEP_S / 1800.0)
    vals = np.exp(np.linspace(-LOG_SPAN, LOG_SPAN, NGRID))
    lab = np.zeros(n, np.int64); par = np.full(n, -1, np.int64); nfo = np.zeros(n, np.int64)
    fol = np.zeros((n, NCAP), np.int64)
    sd = ob.copy(); cf = np.zeros((n, 2))
    state = np.zeros((NI, nslot), np.int64)
    pendo = np.zeros(n); massS = np.zeros(n); massO = np.zeros(n)
    tied = tied or blind
    eps = np.full(NI, 0.1); kap = 0.0 if (indep or face) else 0.5
    if face:
        eps = np.full(NI, 1e-6)
    if epsfix is not None:
        eps = np.asarray(epsfix, float)
    fix_eps = face or epsfix is not None

    keep_from = sweeps // 2
    sums = {"S": np.zeros((NI, NI)), "O": np.zeros((NI, NI)), "C": np.zeros((NI, NI)), "f": np.zeros(NI),
            "eps": np.zeros(NI), "kap": 0.0}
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
                    kap, prv, nxt, lab, par, nfo, fol, sd, cf, rng.uniform(size=n), rng.uniform(size=n), pendo, bursts,
                    inherit, blind)
        if not blind:
            sweep_decision_sides(t, inst, ob, lab, par, nfo, fol, sd, cf, S, O, cpar, gpar, eps, kap, prv, nxt,
                                 rng.uniform(size=n))
            eps, kap = update_errors(inst, ob, sd, prv, per_inst, eps if fix_eps else None,
                                     kap if (indep or face) else None)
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
            sums["eps"] += eps; sums["kap"] += kap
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
            "R": spectral_radius((Sm + Om) @ (np.eye(NI) + C)), "f": est["f"], "eps": est["eps"],
            "diag": {"c": cpar.round(3).tolist(), "gamma": gpar.round(4).tolist(), "eps": est["eps"].round(4).tolist(), "kap": round(float(est["kap"]), 4),
                     "pn": pn.round(4).tolist(), "h": h.round(4).tolist(), "level_logsd": round(lsd, 4),
                     "followon_share": float((lab == 1).mean()), "C": C.round(4).tolist(), "n_trades": int(n)}}


def to_output(res):
    mat = lambda M: [[float(x) for x in row] for row in np.where(np.asarray(M) < 1e-6, 0.0, np.asarray(M)).round(6)]
    vec = lambda v: [float(x) for x in np.clip(v, 0.0, 1.0).round(6)]
    return {"same_side_response": mat(res["S"]), "opposite_side_response": mat(res["O"]),
            "imbalance_reflexivity": round(float(res["Rimb"]), 6), "endogenous_fraction": vec(res["f"]),
            "misclassified_fraction": vec(res["eps"])}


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
    ap.add_argument("--nolevel", action="store_true")
    ap.add_argument("--noburst", action="store_true")
    ap.add_argument("--noinherit", action="store_true")
    ap.add_argument("--face", action="store_true")
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--tied", action="store_true")
    ap.add_argument("--indep", action="store_true")
    ap.add_argument("--thresh", type=float, default=0.0)
    a = ap.parse_args(argv)
    t0 = time.time()
    epsfix = None
    if a.thresh > 0:
        tr = pd.read_csv(os.path.join(a.data_dir, "trades.csv"))
        epsfix = thresh_eps(tr["time"].to_numpy(float), tr["instrument"].to_numpy(), (tr["side"] == "buy").to_numpy(),
                            a.thresh)
    res = fit(a.data_dir, a.sweeps, a.seed, not a.nolevel, not a.noburst, not a.noinherit, a.face, epsfix, a.blind,
              a.tied, a.indep)
    with open(a.output, "w") as fh:
        json.dump(to_output(res), fh, indent=1)
    if a.diag:
        d = dict(res["diag"]); d["seconds"] = round(time.time() - t0, 1); d["reflexivity"] = res["R"]
        if epsfix is not None:
            d["epsfix"] = list(map(float, epsfix))
        with open(a.diag, "w") as fh:
            json.dump(d, fh, indent=1)


if __name__ == "__main__":
    main()
