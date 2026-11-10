"""Reference estimator for informed-trade-cascades.

Model (the stated one; its unstated parts made flexible):
  * a decision's primary trade is exogenous or evoked by one earlier trade (its parent); a trade of instrument j
    evokes, on instrument i, Poisson(B0[i, j]) decisions if the trade belongs to an exogenous decision and
    Poisson(B1[i, j]) if it belongs to an evoked one; delays from the stated truncated power law g_j
    (2 <= c_j <= 20 s, 0.4 <= gamma_j <= 0.9, support [0, 600] s), the same for both causes;
  * exogenous primary trades: Cox process L_i(t) phi_i(hour of day), phi a 24-bin daily profile, L_i a hidden
    level modelled as a Markov jump process on a 41-point log grid over 60-s steps (stay with probability 1 - p,
    otherwise redraw from a log-normal prior; p and the log-sd estimated);
  * every decision has n >= 0 further trades within 2 s of its primary trade, with a free count law r_n
    (n <= 15), a free instrument matrix q (row = primary instrument) and a delay histogram (8 bins), shared by both
    causes; further trades never lead further trades; every trade has the cause of its decision.

Fit: stochastic EM (Celeux and Diebolt 1985). Each sweep (1) samples the level paths by forward filtering /
backward sampling from the exogenous primary trades, (2) re-draws the role of every trade in time order
(exogenous primary trade; further trade of an earlier primary trade within 2 s; evoked primary trade of an
earlier trade within 600 s) from its full conditional, (3) re-estimates the parameters. The cause of a decision
enters the likelihood of every evocation by its trades: switching a decision between exogenous and evoked
multiplies the likelihood by prod_x prod_i (B0[i, c_x] / B1[i, c_x])^{kids_i(x)} exp(-(B0 - B1)[i, c_x] G_x) over
its trades x (kids_i(x): evoked primary trades on i whose parent is x; G_x: kernel mass of x inside the record).
These log-ratios are kept per trade and summed per decision, so the role update stays exact and local.

Reported (averages over the second half of the sweeps): B0, B1; the reflexivity, spectral radius of
(I + M) B1 with M[k, i] the further trades on k per decision on i; the endogenous fraction, the average
probability that a trade belongs to an evoked decision (Rao-Blackwellised).

usage: python3 estimate.py --data-dir DIR --output FILE.json [--diag FILE.json]
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

D = 3
SUPPORT = 600.0
WINDOW = 2.0
DAY = 86400.0
STEP = 60.0
HOURS = 24
GRID = 41
GRID_HALF_WIDTH = 3.0
DELAY_BINS = 8
MAX_FURTHER = 15
C_RANGE = (2.0, 20.0)
G_RANGE = (0.4, 0.9)
FLOOR = 1e-6


# ----------------------------------------------------------------------------------------------- kernel
@njit(cache=False)
def kern_pdf(s, c, g):
    mass = 1.0 - (1.0 + SUPPORT / c) ** (-g)
    return (g / c) * (1.0 + s / c) ** (-(1.0 + g)) / mass


def kern_cdf(s, c, g):
    """Vectorised truncated power-law distribution function (s may be an array)."""
    s = np.minimum(np.asarray(s, float), SUPPORT)
    mass = 1.0 - (1.0 + SUPPORT / c) ** (-g)
    return (1.0 - (1.0 + s / c) ** (-g)) / mass


@njit(cache=False)
def kern_negloglik(x, lags, horizon):
    """Truncated likelihood of the parent-child delays of one parent instrument, with every parent's mass
    limited by the end of the record (horizon = time left after the parent)."""
    c = np.exp(x[0]); g = np.exp(x[1])
    mass = 1.0 - (1.0 + SUPPORT / c) ** (-g)
    ll = 0.0
    for s in lags:
        ll += np.log(max((g / c) * (1.0 + s / c) ** (-(1.0 + g)) / mass, 1e-300))
    tot = 0.0
    for h in horizon:
        hh = min(h, SUPPORT)
        tot += (1.0 - (1.0 + hh / c) ** (-g)) / mass
    return -(ll - lags.shape[0] * np.log(tot))


# ----------------------------------------------------------------------------------------------- candidates
@njit(cache=False)
def earlier_within(t):
    """CSR list of the earlier trades within SUPPORT seconds of every trade: start[k]..start[k+1]."""
    n = t.shape[0]
    start = np.zeros(n + 1, np.int64)
    lo = 0
    for k in range(n):
        while t[k] - t[lo] > SUPPORT:
            lo += 1
        start[k + 1] = start[k] + (k - lo)
    who = np.zeros(start[n], np.int64)
    gap = np.zeros(start[n])
    lo = 0; pos = 0
    for k in range(n):
        while t[k] - t[lo] > SUPPORT:
            lo += 1
        for l in range(lo, k):
            who[pos] = l; gap[pos] = t[k] - t[l]; pos += 1
    return start, who, gap


# ----------------------------------------------------------------------------------------------- level
@njit(cache=False)
def sample_level(counts, expo, levels, prior, p_jump, u_end, u_switch, u_pick, path):
    """Forward filtering / backward sampling of a Markov jump level for every instrument.
    counts[i, s]: exogenous primary trades in step s; expo[i, s]: profile mass of step s.
    Returns (number of jumps, sum of squared log-levels of fresh draws, number of fresh draws)."""
    ns = counts.shape[1]; nq = levels.shape[0]
    loglev = np.log(levels)
    filt = np.zeros((ns, nq))
    n_jump = 0.0; sq = 0.0; n_draw = 0.0
    for i in range(D):
        for s in range(ns):
            top = -1e300
            for q in range(nq):
                v = counts[i, s] * loglev[q] - levels[q] * expo[i, s]
                filt[s, q] = v
                if v > top:
                    top = v
            for q in range(nq):
                filt[s, q] = np.exp(filt[s, q] - top)
        z = 0.0
        for q in range(nq):
            filt[0, q] *= prior[q]; z += filt[0, q]
        for q in range(nq):
            filt[0, q] /= z
        for s in range(1, ns):
            z = 0.0
            for q in range(nq):
                filt[s, q] *= (1.0 - p_jump) * filt[s - 1, q] + p_jump * prior[q]
                z += filt[s, q]
            for q in range(nq):
                filt[s, q] /= z
        acc = 0.0; cur = nq - 1
        for q in range(nq):
            acc += filt[ns - 1, q]
            if u_end[i] <= acc:
                cur = q; break
        path[i, ns - 1] = cur
        for s in range(ns - 2, -1, -1):
            keep = (1.0 - p_jump) * filt[s, cur]
            fresh = p_jump * prior[cur]
            if u_switch[i, s] < fresh / (fresh + keep):
                n_jump += 1.0; sq += loglev[cur] ** 2; n_draw += 1.0
                acc = 0.0; nxt = nq - 1
                for q in range(nq):
                    acc += filt[s, q]
                    if u_pick[i, s] <= acc:
                        nxt = q; break
                cur = nxt
            path[i, s] = cur
        sq += loglev[path[i, 0]] ** 2; n_draw += 1.0
    return n_jump, sq, n_draw


# ----------------------------------------------------------------------------------------------- roles
EXO, FURTHER, EVOKED = 0, 1, 2


@njit(cache=False)
def lead_of(x, role, parent):
    return parent[x] if role[x] == FURTHER else x


@njit(cache=False)
def sweep_roles(inst, step, hour, start, who, gap, lev_val, path, prof, B0, B1, cpar, gpar, rcount, qmat, hist,
                role, parent, nfur, kids, gain, dgain, logratio, u, p_endo, mode):
    """Re-draw the role of every trade in time order from its full conditional.
    gain[x]: log-likelihood of x's evocations with x exogenous minus with x endogenous; dgain[l]: sum of gain over
    the decision whose primary trade is l; logratio[i, j] = log B0[i, j] - log B1[i, j].
    mode (controls only; 0 for the reference): 1 = no further trades (no bursts), 2 = further trades never carry
    their decision's cause in their own evocations (they always evoke with B1)."""
    noburst = (mode & 1) != 0; noinherit = (mode & 2) != 0
    n = inst.shape[0]; bw = WINDOW / DELAY_BINS
    grow = np.zeros(MAX_FURTHER + 1)
    for m in range(MAX_FURTHER):
        grow[m] = (m + 1) * rcount[m + 1] / max(rcount[m], 1e-300)
    w = np.zeros(8192); kind = np.zeros(8192, np.int64); src = np.zeros(8192, np.int64)
    for k in range(n):
        i = inst[k]
        leads = nfur[k] > 0                     # a trade with further trades stays a primary trade
        # take k out of its current role
        if role[k] == FURTHER:
            l = parent[k]; nfur[l] -= 1
            if not noinherit:
                dgain[l] -= gain[k]
            dgain[k] = gain[k]
        elif role[k] == EVOKED:
            l = parent[k]; kids[l, i] -= 1; gain[l] -= logratio[i, inst[l]]
            dgain[l if noinherit else lead_of(l, role, parent)] -= logratio[i, inst[l]]
        w_exo_dec = np.exp(min(dgain[k], 60.0))    # k's decision exogenous (relative to evoked)
        w_exo_own = 1.0 if noinherit else np.exp(min(gain[k], 60.0))     # k alone exogenous (as a further trade)
        w[0] = lev_val[path[i, step[k]]] * prof[i, hour[k]] * rcount[0] * w_exo_dec
        kind[0] = EXO; src[0] = -1
        tot = w[0]; endo = 0.0; m = 1
        for e in range(start[k], start[k + 1]):
            if m >= 8190:
                break
            l = who[e]; j = inst[l]
            lead = lead_of(l, role, parent)
            exo_parent = (role[l] == EXO) if noinherit else (role[lead] == EXO)
            b = B0[i, j] if exo_parent else B1[i, j]
            v = b * kern_pdf(gap[e], cpar[j], gpar[j]) * rcount[0]
            w[m] = v; kind[m] = EVOKED; src[m] = l; tot += v; endo += v; m += 1
            if (not noburst) and (not leads) and gap[e] <= WINDOW and gap[e] > 0.0 and role[l] != FURTHER and nfur[l] < MAX_FURTHER:
                v = grow[nfur[l]] * qmat[j, i] * hist[min(int(gap[e] / bw), DELAY_BINS - 1)] / bw
                if role[lead] == EXO:
                    v *= w_exo_own
                else:
                    endo += v
                w[m] = v; kind[m] = FURTHER; src[m] = l; tot += v; m += 1
        p_endo[k] = endo / tot
        x = u[k] * tot; acc = 0.0; pick = m - 1
        for r in range(m):
            acc += w[r]
            if x <= acc:
                pick = r; break
        role[k] = kind[pick]; parent[k] = src[pick]
        if kind[pick] == FURTHER:
            l = src[pick]; nfur[l] += 1
            if not noinherit:
                dgain[l] += gain[k]
        elif kind[pick] == EVOKED:
            l = src[pick]; kids[l, i] += 1; gain[l] += logratio[i, inst[l]]
            dgain[l if noinherit else lead_of(l, role, parent)] += logratio[i, inst[l]]


# ----------------------------------------------------------------------------------------------- fit
def spectral_radius(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def fit(data_dir, sweeps=300, seed=0, pooled=False, nolevel=False, noburst=False, noinherit=False):
    rng = np.random.default_rng(seed)
    trades = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t_start, t_end = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = trades["time"].to_numpy(float) - t_start
    inst = trades["instrument"].to_numpy(np.int64)
    order = np.argsort(t, kind="stable"); t, inst = t[order], inst[order]
    n = len(t); span = t_end - t_start
    nsteps = int(span / STEP)
    step = np.minimum((t / STEP).astype(np.int64), nsteps - 1)
    hour = (((t + t_start) % DAY) / 3600.0).astype(np.int64) % HOURS
    step_hour = ((((np.arange(nsteps) + 0.5) * STEP + t_start) % DAY) / 3600.0).astype(np.int64) % HOURS
    horizon = span - t
    start, who, gap = earlier_within(t)
    n_by = np.bincount(inst, minlength=D).astype(float)

    B0 = np.full((D, D), 0.15); B1 = np.full((D, D), 0.08)
    cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    rcount = np.r_[0.8, np.full(MAX_FURTHER, 0.2 / MAX_FURTHER)]
    qmat = np.full((D, D), 1.0 / D); hist = np.full(DELAY_BINS, 1.0 / DELAY_BINS)
    prof = np.repeat((0.4 * n_by / span)[:, None], HOURS, 1)
    log_sd = 0.5; p_jump = 1.0 - np.exp(-STEP / 1800.0)
    loglev = np.linspace(-GRID_HALF_WIDTH, GRID_HALF_WIDTH, GRID)
    lev_val = np.ones(GRID) if nolevel else np.exp(loglev)
    role = np.zeros(n, np.int64); parent = np.full(n, -1, np.int64); nfur = np.zeros(n, np.int64)
    kids = np.zeros((n, D), np.int64)
    path = np.zeros((D, nsteps), np.int64); p_endo = np.zeros(n)
    mass = np.empty(n)
    for j in range(D):
        sel = inst == j
        mass[sel] = kern_cdf(horizon[sel], cpar[j], gpar[j])
    burn = sweeps // 2
    acc = {"B0": np.zeros((D, D)), "B1": np.zeros((D, D)), "M": np.zeros((D, D)), "f": np.zeros(D),
           "R": 0.0, "R_pooled": 0.0, "R0": 0.0}
    n_acc = 0
    for sw in range(sweeps):
        # (1) level
        prior = np.exp(-0.5 * (loglev / log_sd) ** 2); prior /= prior.sum()
        exo = role == EXO
        counts = np.zeros((D, nsteps)); np.add.at(counts, (inst[exo], step[exo]), 1.0)
        expo = prof[:, step_hour] * STEP
        n_jump, sq, n_draw = sample_level(counts, expo, lev_val, prior, p_jump, rng.uniform(size=D),
                                          rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), path)
        # (2) roles, with the cause log-ratios of the current parameters
        logratio = np.log(np.maximum(B0, FLOOR)) - np.log(np.maximum(B1, FLOOR))
        comp = ((B0 - B1).T[inst] * mass[:, None]).sum(1)
        if pooled:
            logratio[:] = 0.0; comp[:] = 0.0
        gain = (kids * logratio.T[inst]).sum(1) - comp
        lead = np.where((role == FURTHER) & (not noinherit), parent, np.arange(n))
        dgain = np.bincount(lead, weights=gain, minlength=n)
        sweep_roles(inst, step, hour, start, who, gap, lev_val, path, prof, B0, B1, cpar, gpar, rcount, qmat, hist,
                    role, parent, nfur, kids, gain, dgain, logratio, rng.uniform(size=n), p_endo,
                    int(noburst) + 2 * int(noinherit))
        # (3) parameters
        if not nolevel:
            log_sd = float(np.sqrt(sq / n_draw)); p_jump = min(max(n_jump / ((nsteps - 1) * D), 1e-6), 0.5)
        exo = role == EXO
        num = np.zeros((D, HOURS)); np.add.at(num, (inst[exo], hour[exo]), 1.0)
        den = np.zeros((D, HOURS))
        for i in range(D):
            np.add.at(den[i], step_hour, lev_val[path[i]] * STEP)
        prof = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ev = np.flatnonzero(role == EVOKED); par = parent[ev]; lags = t[ev] - t[par]
        for j in range(D):
            sel = inst[par] == j
            if sel.sum() < 5:
                continue
            res = minimize(kern_negloglik, np.log([cpar[j], gpar[j]]), args=(lags[sel], horizon[inst == j]),
                           method="L-BFGS-B", bounds=[np.log(C_RANGE), np.log(G_RANGE)], options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        for j in range(D):
            sel = inst == j
            mass[sel] = kern_cdf(horizon[sel], cpar[j], gpar[j])
        lead = np.where(role == FURTHER, parent, np.arange(n))
        endo_trade = role[lead] == EVOKED
        power = endo_trade | ((role == FURTHER) & noinherit)     # trades that evoke with B1
        for cause, Bc in ((False, B0), (True, B1)):
            pick = (power[par] == cause) if not pooled else np.ones(len(par), bool)
            mine = (power == cause) if not pooled else np.ones(n, bool)
            cnt = np.zeros((D, D)); np.add.at(cnt, (inst[ev[pick]], inst[par[pick]]), 1.0)
            expos = np.bincount(inst[mine], weights=mass[mine], minlength=D)
            Bc[:] = cnt / np.maximum(expos[None, :], 1e-12)
        prim = role != FURTHER
        fur = np.flatnonzero(role == FURTHER); fl = parent[fur]
        h = np.bincount(nfur[prim], minlength=MAX_FURTHER + 1)[:MAX_FURTHER + 1].astype(float) + 0.5
        rcount = h / h.sum()
        qc = np.zeros((D, D)); np.add.at(qc, (inst[fl], inst[fur]), 1.0); qc += 0.5
        qmat = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fur] - t[fl]) / (WINDOW / DELAY_BINS)).astype(int), DELAY_BINS - 1),
                         minlength=DELAY_BINS).astype(float) + 0.5
        hist = hb / hb.sum()
        if sw >= burn:
            M = np.zeros((D, D)); np.add.at(M, (inst[fur], inst[fl]), 1.0)
            M /= np.maximum(np.bincount(inst[prim], minlength=D), 1)[None, :]
            exo_j = np.bincount(inst[~endo_trade], minlength=D).astype(float)
            Bbar = (B0 * exo_j[None, :] + B1 * (n_by - exo_j)[None, :]) / n_by[None, :]
            acc["B0"] += B0; acc["B1"] += B1; acc["M"] += M
            acc["R"] += spectral_radius((np.eye(D) + M) @ B1)
            acc["R0"] += spectral_radius((np.eye(D) + M) @ B0)
            acc["R_pooled"] += spectral_radius((np.eye(D) + M) @ Bbar)
            acc["f"] += np.bincount(inst, weights=p_endo, minlength=D) / n_by
            n_acc += 1
    out = {k: v / n_acc for k, v in acc.items()}
    diag = {k: (np.round(v, 6).tolist() if isinstance(v, np.ndarray) else round(float(v), 6)) for k, v in out.items()}
    diag.update(c=cpar.round(3).tolist(), gamma=gpar.round(4).tolist(), log_sd=round(log_sd, 4),
                mean_dwell_s=round(STEP / p_jump, 1), further_count_law=rcount.round(4).tolist(),
                further_instrument=qmat.round(4).tolist(), further_share=float((role == FURTHER).mean()),
                sweeps=sweeps, seed=seed, pooled=pooled, nolevel=nolevel, noburst=noburst, noinherit=noinherit)
    return out, diag


def estimate(data_dir, **kw):
    out, diag = fit(data_dir, **kw)
    B0 = np.where(out["B0"] < 1e-4, 0.0, out["B0"])
    B1 = np.where(out["B1"] < 1e-4, 0.0, out["B1"])
    f = np.clip(out["f"], 0.0, 1.0)
    answer = {"exogenous_response": [[float(x) for x in row] for row in B0.round(6)],
              "endogenous_response": [[float(x) for x in row] for row in B1.round(6)],
              "reflexivity": float(round(out["R"], 6)),
              "endogenous_fraction": [float(x) for x in f.round(6)]}
    return answer, diag


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--sweeps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pooled", action="store_true", help="control: one response matrix for both causes")
    ap.add_argument("--nolevel", action="store_true", help="control: no activity level")
    ap.add_argument("--noburst", action="store_true", help="control: no bursts (every fast pair an evocation)")
    ap.add_argument("--noinherit", action="store_true", help="control: further trades always evoke with B1")
    ap.add_argument("--diag", default=None)
    a = ap.parse_args()
    answer, diag = estimate(a.data_dir, sweeps=a.sweeps, seed=a.seed, pooled=a.pooled, nolevel=a.nolevel,
                            noburst=a.noburst, noinherit=a.noinherit)
    with open(a.output, "w") as fh:
        json.dump(answer, fh, indent=1)
    if a.diag:
        with open(a.diag, "w") as fh:
            json.dump(diag, fh, indent=1)
