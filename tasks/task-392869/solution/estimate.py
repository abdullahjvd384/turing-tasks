"""Reference estimator for followon-print-reflexivity (task 392869).

Model (the stated one; its unstated parts made flexible)
  * Roles. Every trade is the primary (first) trade of a decision or a follow-on trade of an earlier primary trade
    within 2 s. Every primary trade, exogenous or evoked, may lead follow-on trades; their number law p_n (n = 0..15,
    unrestricted), their instrument matrix q[j][k] (j = instrument of the primary trade) and their delay histogram
    h (8 bins on (0, 2] s) are free and shared by exogenous and evoked decisions. Follow-on trades lead nothing.
  * Responses. A primary trade of instrument j evokes decisions on instrument i at rate BP[i][j] g_j(s), a follow-on
    trade at rate BL[i][j] g_j(s), s the delay; g_j is the stated truncated power law (2 <= c_j <= 20 s,
    0.4 <= gamma_j <= 0.9, support [0, 600] s), the same for both roles.
  * Exogenous primary trades: a Cox process L_i(t) phi_i(hour), phi a 24-bin daily profile, L_i a hidden level
    modelled as a Markov jump process on a 41-point log grid (each 60-s step keeps the value with probability 1 - p
    or redraws it from a log-normal prior; p and the log-sd estimated).
  * Causes: all trades of an evoked decision are endogenous (cause inheritance).

Fit: stochastic EM (Celeux and Diebolt 1985). Each sweep: (1) the level paths by forward filtering / backward
sampling from the exogenous primary trades; (2) a Gibbs pass in time order over the latent label of every trade
(exogenous primary, follow-on of an earlier primary within 2 s, or evoked primary of an earlier trade within 600 s).
The burst part enters through Janossy-density ratios (n + 1) p_{n+1} / p_n. The ROLE of a trade also fixes how
strongly it evokes, so relabelling trade k between primary and follow-on multiplies the likelihood of the decisions
it currently evokes by prod_i (BL[i][j] / BP[i][j])^{n_i} exp(-sum_i (BL - BP)[i][j] G_k) (n_i its current children
on instrument i, G_k the kernel mass of trade k inside the record); the pass includes this factor. (3) M-step: BP
and BL by counting children (plus half a pseudo-child per entry) per parent role over the parents' kernel mass (exact truncated likelihood with
end-of-record censoring), (c_j, gamma_j) by maximum likelihood within the stated ranges, p_n, q, h, the profile and
the level parameters. 300 sweeps, fixed seed (deterministic); estimates averaged over the second half.

Reported: primary_response = BP, followon_response = BL, reflexivity = spectral radius of BP + BL C with
C[k][j] = E[n] q[j][k] (the decision-level next-generation matrix), endogenous_fraction = average probability that a
trade belongs to an evoked decision (Rao-Blackwellised over the label choice).

Control switches (negative controls, solution/evidence/): --pooled (one response matrix for every trade, #393492's
model), --followzero (follow-on trades evoke nothing), --nolevel (no activity level), --noburst (no bursts),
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
C_BOUNDS = (2.0, 20.0)
G_BOUNDS = (0.4, 0.9)
MAXCAND = 8192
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
    """Forward filtering / backward sampling of each instrument's level path from its exogenous primary trades.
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


# ---------------------------------------------------------------- latent labels
@njit(cache=False)
def sweep_roles(inst, slot, hbin, start, src, gap, vals, state, prof, BP, BL, mass, cpar, gpar, pn, q, h,
                lab, par, nfo, kids, u, pendo, bursts, inherit):
    """One Gibbs pass in time order. lab: 0 exogenous primary, 1 follow-on, 2 evoked primary; par: the primary trade
    (follow-on) or the evoking trade (evoked primary); nfo[k]: follow-on trades of primary k; kids[k, i]: evoked
    primary trades on instrument i whose parent is k. pendo[k]: probability that trade k is endogenous."""
    n = inst.shape[0]; bw = WIN / NH
    jan = np.zeros(NCAP + 1)
    for m in range(NCAP):
        jan[m] = (m + 1) * pn[m + 1] / max(pn[m], 1e-300)
    lP = np.log(np.maximum(BP, 1e-12)); lL = np.log(np.maximum(BL, 1e-12))
    w = np.zeros(MAXCAND); kd = np.zeros(MAXCAND, np.int64); who = np.zeros(MAXCAND, np.int64)
    for k in range(n):
        leads = nfo[k] > 0                      # a trade with follow-on trades stays a primary trade
        if lab[k] == 1:
            nfo[par[k]] -= 1
        elif lab[k] == 2:
            kids[par[k], inst[k]] -= 1
        i = inst[k]
        # likelihood of k's current children if k is a follow-on trade, relative to k as a primary trade
        lr = 0.0
        for a in range(NI):
            lr += kids[k, a] * (lL[a, i] - lP[a, i]) - (BL[a, i] - BP[a, i]) * mass[k]
        as_follow = np.exp(min(lr, 700.0))
        w[0] = vals[state[i, slot[k]]] * prof[i, hbin[k]] * pn[0]; kd[0] = 0; who[0] = -1
        tot = w[0]; endo = 0.0; m = 1
        for e in range(start[k], start[k + 1]):
            if m >= MAXCAND - 2:
                break
            l = src[e]; j = inst[l]
            b = BL[i, j] if lab[l] == 1 else BP[i, j]
            v = b * kern_pdf(gap[e], cpar[j], gpar[j]) * pn[0]
            w[m] = v; kd[m] = 2; who[m] = l; tot += v; endo += v; m += 1
            if bursts and (not leads) and gap[e] <= WIN and gap[e] > 0.0 and lab[l] != 1 and nfo[l] < NCAP:
                hb = min(int(gap[e] / bw), NH - 1)
                v = jan[nfo[l]] * q[j, i] * h[hb] / bw * as_follow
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
        lab[k] = kd[pick]; par[k] = who[pick]
        if kd[pick] == 1:
            nfo[who[pick]] += 1
        elif kd[pick] == 2:
            kids[who[pick], i] += 1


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


def update_responses(inst, lab, par, mass, mode):
    """Children per parent role over the parents' kernel mass, with half a pseudo-child per entry (PSEUDO): an entry
    estimated at exactly 0 would be an absorbing state of the stochastic EM (no child could ever be attributed to
    that parent role again); the pseudo-count moves a true zero by at most 0.5 / (kernel mass of the parents), below
    2e-4 here. mode: 'roles', 'pooled' or 'followzero'."""
    ev = np.flatnonzero(lab == 2)
    pa = par[ev]
    fo_parent = lab[pa] == 1
    cP = np.zeros((NI, NI)); cL = np.zeros((NI, NI))
    np.add.at(cP, (inst[ev[~fo_parent]], inst[pa[~fo_parent]]), 1.0)
    cP += PSEUDO
    np.add.at(cL, (inst[ev[fo_parent]], inst[pa[fo_parent]]), 1.0)
    cL += PSEUDO
    fo = lab == 1
    mP = np.bincount(inst[~fo], weights=mass[~fo], minlength=NI)
    mL = np.bincount(inst[fo], weights=mass[fo], minlength=NI)
    if mode == "pooled":
        B = (cP + cL - PSEUDO) / np.maximum(mP + mL, 1e-12)[None, :]
        return B, B.copy(), fo_parent
    BP = cP / np.maximum(mP, 1e-12)[None, :]
    if mode == "followzero":
        return BP, np.full((NI, NI), 1e-9), fo_parent
    return BP, cL / np.maximum(mL, 1e-12)[None, :], fo_parent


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


# ---------------------------------------------------------------- driver
def fit(data_dir, sweeps=300, seed=0, mode="roles", level=True, bursts=True, inherit=True):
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

    BP = np.full((NI, NI), 0.1); BL = np.full((NI, NI), 0.1)
    cpar = np.full(NI, 6.0); gpar = np.full(NI, 0.6)
    pn = np.r_[0.8, np.full(NCAP, 0.2 / NCAP)]
    q = np.full((NI, NI), 1.0 / NI); h = np.full(NH, 1.0 / NH)
    prof = np.repeat((0.4 * per_inst / span)[:, None], NBIN, 1)
    lsd = 0.5; pj = 1.0 - np.exp(-STEP_S / 1800.0)
    vals = np.exp(np.linspace(-LOG_SPAN, LOG_SPAN, NGRID))
    lab = np.zeros(n, np.int64); par = np.full(n, -1, np.int64); nfo = np.zeros(n, np.int64)
    kids = np.zeros((n, NI), np.int64)
    state = np.zeros((NI, nslot), np.int64)
    pendo = np.zeros(n); mass = np.zeros(n)

    keep_from = sweeps // 2
    sums = {"BP": np.zeros((NI, NI)), "BL": np.zeros((NI, NI)), "C": np.zeros((NI, NI)), "f": np.zeros(NI),
            "fo_parent": 0.0}
    kept = 0
    for sw in range(sweeps):
        prior = np.exp(-0.5 * (np.log(vals) / lsd) ** 2); prior /= prior.sum()
        redraw, sq, nd = sample_level(inst, slot, lab == 0, prof, slot_bin, nslot, vals, prior, pj,
                                      rng.uniform(size=(NI, nslot)), rng.uniform(size=(NI, nslot)), state, level)
        kernel_mass(inst, room, cpar, gpar, mass)
        sweep_roles(inst, slot, hbin, start, src, gap, vals, state, prof, BP, BL, mass, cpar, gpar, pn, q, h,
                    lab, par, nfo, kids, rng.uniform(size=n), pendo, bursts, inherit)
        if level:
            lsd = float(np.sqrt(sq / nd)); pj = min(max(redraw / ((nslot - 1) * NI), 1e-6), 0.5)
        prof = update_profile(inst, hbin, lab, vals, state, slot_bin)
        update_kernel(t, inst, lab, par, room, cpar, gpar)
        kernel_mass(inst, room, cpar, gpar, mass)
        BP, BL, fo_parent = update_responses(inst, lab, par, mass, mode)
        pn, q, h = update_bursts(t, inst, lab, par, nfo)
        if sw >= keep_from:
            sums["BP"] += BP; sums["BL"] += BL
            sums["C"] += float((np.arange(NCAP + 1) * pn).sum()) * q.T
            sums["f"] += np.bincount(inst, weights=pendo, minlength=NI) / per_inst
            sums["fo_parent"] += float(fo_parent.mean()) if fo_parent.size else 0.0
            kept += 1
    est = {k: v / kept for k, v in sums.items()}
    Bp, Bl, C = est["BP"], est["BL"], est["C"]
    if not bursts:
        Bl = Bp.copy()
    return {"BP": Bp, "BL": Bl, "C": C, "R": spectral_radius(Bp + Bl @ C), "f": est["f"],
            "diag": {"c": cpar.round(3).tolist(), "gamma": gpar.round(4).tolist(), "pn": pn.round(4).tolist(),
                     "q": q.round(4).tolist(), "h": h.round(4).tolist(), "level_logsd": round(lsd, 4),
                     "level_dwell_s": round(STEP_S / pj, 1), "followon_share": float((lab == 1).mean()),
                     "followon_parent_share": est["fo_parent"], "C": C.round(4).tolist(), "n_trades": int(n)}}


def to_output(res):
    mat = lambda M: [[float(x) for x in row] for row in np.where(np.asarray(M) < 1e-6, 0.0, np.asarray(M)).round(6)]
    return {"primary_response": mat(res["BP"]), "followon_response": mat(res["BL"]),
            "reflexivity": round(float(res["R"]), 6),
            "endogenous_fraction": [float(x) for x in np.clip(res["f"], 0.0, 1.0).round(6)]}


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
    ap.add_argument("--pooled", action="store_true")
    ap.add_argument("--followzero", action="store_true")
    ap.add_argument("--nolevel", action="store_true")
    ap.add_argument("--noburst", action="store_true")
    ap.add_argument("--noinherit", action="store_true")
    a = ap.parse_args(argv)
    mode = "pooled" if a.pooled else ("followzero" if a.followzero else "roles")
    t0 = time.time()
    res = fit(a.data_dir, a.sweeps, a.seed, mode, not a.nolevel, not a.noburst, not a.noinherit)
    with open(a.output, "w") as fh:
        json.dump(to_output(res), fh, indent=1)
    if a.diag:
        d = dict(res["diag"]); d["seconds"] = round(time.time() - t0, 1)
        with open(a.diag, "w") as fh:
            json.dump(d, fh, indent=1)


if __name__ == "__main__":
    main()
