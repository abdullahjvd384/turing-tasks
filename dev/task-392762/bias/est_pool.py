"""Reference estimator for anticipated-block-reflexivity.

The record is a Poisson cluster process that is not adapted to its own past: an anticipatory trade is caused by a
LATER decision, so no conditional intensity given the past exists and the usual intensity-based Hawkes likelihood
does not apply. The complete-data likelihood of the cluster representation does: given every trade's role and
parent it is a product of Poisson-process and finite-cluster densities. The estimator samples those roles.

Latent role of every trade:
  0  primary trade of an exogenous decision: Cox process with rate L_i(t) phi_i(hour); L_i(t) = C(t) D_i(t) a hidden
     level, the product of a common factor C and an instrument factor D_i (the stated structure), each a Markov
     refresh process on a log grid, 60-s steps: keep the value or redraw it from a log-normal prior;
     phi_i a 24-bin daily profile
  1  leg: a later trade of the burst of an earlier primary trade of role 0 or 2 (0.01-2 s after it); legs never
     lead legs; a burst with n legs gains one with weight (n + 1) p_{n+1} / p_n q h (Janossy ratio; p the
     unrestricted count law, n <= 15, q the leg-instrument matrix, h an 8-bin delay histogram), shared by
     exogenous and evoked decisions
  2  primary trade of an evoked decision: parent an earlier trade within 600 s, intensity B[i][j] g_j(lag) with
     the stated truncated power law (c_j in [2, 20] s, gamma_j in [0.4, 0.9])
  3  anticipatory trade: a single-trade decision whose parent is a LATER block (a role-0 primary trade with at least
     one leg) 2-60 s after it; a block with m anticipatory trades gains one with weight (m + 1) r_{m+1} / r_m a w
     (r the unrestricted count law, m <= 15, a the anticipation-instrument matrix, w a 16-bin log-spaced lead histogram)
Non-local factors: an exogenous single decision that gains its first leg becomes a block and pays r_0 (the
probability that a block has no anticipatory trade); a block primary choosing between exogenous and evoked pays r_m
for its m attached anticipatory trades on the exogenous side only (evoked decisions are never anticipated); a
primary single decision pays p_0, an anticipatory decision does not (it is never a burst).

Fit: stochastic EM (Celeux and Diebolt 1985). Each sweep updates every role by Gibbs in time order, then every
(block primary, parent-or-anticipatory trade) pair by a blocked Gibbs step (pair_pass: 'block evoked by x' and
'exogenous block anticipated by x' are both likely, the single-site path between them is not), samples the
level paths by forward filtering / backward sampling from the exogenous primary trades (the three
instrument factors given the common one, then the common factor given the three), then the M-step: B and
(c_j, gamma_j) by the exact truncated likelihood with end-of-record censoring, p, q, h, r, a, w, the profile and the
level parameters. Estimates average the second half of 400 sweeps (seed 0, deterministic):
  A[i][j] = (instrument-i evoked primary trades and legs of evoked decisions whose parent is of instrument j) /
            (kernel mass of the instrument-j trades within the record)
  endogenous / anticipatory fraction: Rao-Blackwellised role probabilities averaged over each instrument's trades.

usage: python3 estimate.py --data-dir DIR --output FILE.json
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
CUT = 600.0
DAY = 86400.0
LEG_A, LEG_B = 0.0085, 2.0015          # recorded leg lags (true window 0.01-2 s, times rounded to 1 ms)
LEAD_A, LEAD_B = 1.9985, 60.0015       # recorded anticipation leads (true window 2-60 s)
NLEG = 15
NANT = 15
HL = 8
HA = 16                                # lead histogram: log-spaced bins (0.47 s wide at the 2-s floor)
LQ = np.log(LEAD_B / LEAD_A) / HA
DT = 60.0
QL = 37
LOGR = 2.7
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
SWEEPS = 400
POOL = int(os.environ.get("POOL", "20"))


@njit(cache=False)
def neighbours(t):
    """CSR lists: earlier trades within CUT (with lags), later trades whose lead lies in the anticipation window."""
    N = t.shape[0]
    bp = np.zeros(N + 1, np.int64)
    lo = 0
    for k in range(N):
        while t[k] - t[lo] > CUT:
            lo += 1
        bp[k + 1] = bp[k] + (k - lo)
    bi = np.empty(bp[N], np.int64); bl = np.empty(bp[N])
    lo = 0; w = 0
    for k in range(N):
        while t[k] - t[lo] > CUT:
            lo += 1
        for l in range(k - 1, lo - 1, -1):
            bi[w] = l; bl[w] = t[k] - t[l]; w += 1
    fp = np.zeros(N + 1, np.int64)
    for k in range(N):
        cnt = 0
        z = k + 1
        while z < N and t[z] - t[k] <= LEAD_B:
            if t[z] - t[k] >= LEAD_A:
                cnt += 1
            z += 1
        fp[k + 1] = fp[k] + cnt
    fi = np.empty(fp[N], np.int64); fl = np.empty(fp[N])
    w = 0
    for k in range(N):
        z = k + 1
        while z < N and t[z] - t[k] <= LEAD_B:
            d = t[z] - t[k]
            if d >= LEAD_A:
                fi[w] = z; fl[w] = d; w += 1
            z += 1
    return bp, bi, bl, fp, fi, fl


@njit(cache=False)
def lead_density(d, ah):
    """Density at lead d of the log-binned lead histogram ah (probabilities per bin)."""
    b = min(max(int(np.log(d / LEAD_A) / LQ), 0), HA - 1)
    return ah[b] / (LEAD_A * np.exp(b * LQ) * (np.exp(LQ) - 1.0))


@njit(cache=False)
def lomax_pdf(s, c, g):
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    return g / (c * z) * (1.0 + s / c) ** (-1.0 - g)


@njit(cache=False)
def eligible(mode, lab, nleg):
    """May this decision have anticipatory trades? mode 1 = the stated rule (exogenous blocks); 2, 3 = controls
    (every burst / every exogenous decision); 0 = no anticipation at all."""
    if mode == 1:
        return lab == 0 and nleg > 0
    if mode == 2:
        return (lab == 0 or lab == 2) and nleg > 0
    if mode == 3:
        return lab == 0
    return False


@njit(cache=False)
def sweep(t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, r, aq, ah, mode, comp,
          lab, par, nleg, nant, u, pend, pant):
    """One Gibbs sweep over the roles in time order; pend / pant receive the Rao-Blackwellised probabilities that
    the trade is endogenous / anticipatory under its full conditional."""
    N = t.shape[0]
    hw = (LEG_B - LEG_A) / HL; aw = (LEAD_B - LEAD_A) / HA
    Rl = np.zeros(NLEG + 1)
    for n in range(NLEG):
        Rl[n] = (n + 1) * p[n + 1] / max(p[n], 1e-300)
    Ra = np.zeros(NANT + 1)
    for m in range(NANT):
        Ra[m] = (m + 1) * r[m + 1] / max(r[m], 1e-300)
    r0 = r[0]                            # factor of a decision that becomes a block with no anticipatory trade
    rn = 1.0                             # normaliser of r_m for an anticipated decision
    if not comp:                         # control nocomp: the r_0 factor dropped
        r0 = 1.0
        rn = r[0]
    MAXC = 4096
    wt = np.empty(MAXC); kd = np.empty(MAXC, np.int64); wh = np.empty(MAXC, np.int64)
    for k in range(N):
        i = c[k]
        if lab[k] == 1:
            l = par[k]
            if nant[l] > 0 and nleg[l] == 1 and eligible(mode, lab[l], 1) and not eligible(mode, lab[l], 0):
                pend[k] = 1.0 if lab[l] == 2 else 0.0     # pinned: the only leg of a block with anticipation
                pant[k] = 0.0
                continue
            nleg[l] -= 1
        elif lab[k] == 3:
            nant[par[k]] -= 1
        single = nleg[k] == 0 and nant[k] == 0
        pk0 = 1.0
        if nleg[k] == 0:                     # a primary single-trade decision has probability p_0 of no legs
            pk0 = p[0]
        m = 0; tot = 0.0; ten = 0.0; tan = 0.0
        e0 = eligible(mode, 0, nleg[k])
        if e0 or nant[k] == 0:
            v = lev[i, step[k]] * phi[i, hb[k]] * pk0
            if e0:
                v *= r[nant[k]] / rn
            wt[m] = v; kd[m] = 0; wh[m] = -1; tot += v; m += 1
        e2 = eligible(mode, 2, nleg[k])
        ok2 = e2 or nant[k] == 0
        f2 = pk0
        if e2:
            f2 *= r[nant[k]] / rn
        for pp in range(bp[k], bp[k + 1]):
            if m >= MAXC - 2:
                break
            l = bi[pp]; s = bl[pp]; j = c[l]
            if ok2:
                v = B[i, j] * lomax_pdf(s, kc[j], kg[j]) * f2
                wt[m] = v; kd[m] = 2; wh[m] = l; tot += v; ten += v; m += 1
            if single and s >= LEG_A and s <= LEG_B and (lab[l] == 0 or lab[l] == 2) and nleg[l] < NLEG:
                b = min(int((s - LEG_A) / hw), HL - 1)
                v = Rl[nleg[l]] * q[j, i] * h[b] / hw
                if (not eligible(mode, lab[l], nleg[l])) and eligible(mode, lab[l], nleg[l] + 1):
                    v *= r0
                wt[m] = v; kd[m] = 1; wh[m] = l; tot += v; m += 1
                if lab[l] == 2:
                    ten += v
        if single and mode > 0:
            for pp in range(fp[k], fp[k + 1]):
                if m >= MAXC - 1:
                    break
                z = fi[pp]
                if eligible(mode, lab[z], nleg[z]) and nant[z] < NANT:
                    v = Ra[nant[z]] * aq[c[z], i] * lead_density(fl[pp], ah)
                    wt[m] = v; kd[m] = 3; wh[m] = z; tot += v; tan += v; m += 1
        pend[k] = ten / tot; pant[k] = tan / tot
        x = u[k] * tot; acc = 0.0; s_ = m - 1
        for a in range(m):
            acc += wt[a]
            if x <= acc:
                s_ = a; break
        lab[k] = kd[s_]; par[k] = wh[s_]
        if kd[s_] == 1:
            nleg[wh[s_]] += 1
        elif kd[s_] == 3:
            nant[wh[s_]] += 1


@njit(cache=False)
def single_options(k, zex, t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, Rl, Ra, r, aq, ah,
                   mode, r0, rn, lab, nleg, nant, wt, kd, wh):
    """Options of a SINGLE trade k (no legs, no anticipatory trades; already detached), as in sweep, except the
    option 'anticipatory trade of zex'. Fills wt / kd / wh; returns (number of options, total weight)."""
    hw = (LEG_B - LEG_A) / HL; aw = (LEAD_B - LEAD_A) / HA
    MAXC = wt.shape[0]
    i = c[k]; m = 0; tot = 0.0
    v = lev[i, step[k]] * phi[i, hb[k]] * p[0]
    if eligible(mode, 0, 0):
        v *= r[0] / rn
    wt[m] = v; kd[m] = 0; wh[m] = -1; tot += v; m += 1
    f2 = p[0]
    if eligible(mode, 2, 0):
        f2 *= r[0] / rn
    for pp in range(bp[k], bp[k + 1]):
        if m >= MAXC - 2:
            break
        l = bi[pp]; s = bl[pp]; j = c[l]
        v = B[i, j] * lomax_pdf(s, kc[j], kg[j]) * f2
        wt[m] = v; kd[m] = 2; wh[m] = l; tot += v; m += 1
        if s >= LEG_A and s <= LEG_B and (lab[l] == 0 or lab[l] == 2) and nleg[l] < NLEG:
            b = min(int((s - LEG_A) / hw), HL - 1)
            v = Rl[nleg[l]] * q[j, i] * h[b] / hw
            if (not eligible(mode, lab[l], nleg[l])) and eligible(mode, lab[l], nleg[l] + 1):
                v *= r0
            wt[m] = v; kd[m] = 1; wh[m] = l; tot += v; m += 1
    if mode > 0:
        for pp in range(fp[k], fp[k + 1]):
            if m >= MAXC - 1:
                break
            z = fi[pp]
            if z != zex and eligible(mode, lab[z], nleg[z]) and nant[z] < NANT:
                v = Ra[nant[z]] * aq[c[z], i] * lead_density(fl[pp], ah)
                wt[m] = v; kd[m] = 3; wh[m] = z; tot += v; m += 1
    return m, tot


@njit(cache=False)
def pair_update(z, x, t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, Rl, Ra, r, aq, ah,
                mode, r0, rn, lab, par, nleg, nant, u1, u2, wt, kd, wh, zw, zk, zp):
    """Exact Gibbs draw of (role of z, role of x) from their joint conditional; z a primary trade with legs, x a
    single trade 2-60 s before it."""
    aw = (LEAD_B - LEAD_A) / HA
    # x pinned as the only leg of a block with anticipatory trades: its role is fixed, z alone is updated below
    pinned = False
    if lab[x] == 1:
        w = par[x]
        pinned = nant[w] > 0 and nleg[w] == 1 and eligible(mode, lab[w], 1) and not eligible(mode, lab[w], 0)
    if not pinned:
        if lab[x] == 1:
            nleg[par[x]] -= 1
        elif lab[x] == 3:
            nant[par[x]] -= 1
    m0 = nant[z]
    if pinned:
        mx = 1; sx = 1.0; wt[0] = 1.0; kd[0] = 1; wh[0] = par[x]; wxa = 0.0
    else:
        mx, sx = single_options(x, z, t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, Rl, Ra,
                                r, aq, ah, mode, r0, rn, lab, nleg, nant, wt, kd, wh)
        wxa = 0.0
        if m0 < NANT:
            wxa = Ra[m0] * aq[c[z], c[x]] * lead_density(t[z] - t[x], ah)
    i = c[z]; mz = 0; tz = 0.0
    MAXC = zw.shape[0]
    e0 = eligible(mode, 0, nleg[z])
    if e0 or m0 == 0:
        v = lev[i, step[z]] * phi[i, hb[z]]
        if e0:
            v *= r[m0] / rn * (sx + wxa)
        else:
            v *= sx
        zw[mz] = v; zk[mz] = 0; zp[mz] = -1; tz += v; mz += 1
    e2 = eligible(mode, 2, nleg[z])
    if e2 or m0 == 0:
        for pp in range(bp[z], bp[z + 1]):
            if mz >= MAXC - 1:
                break
            l = bi[pp]; j = c[l]
            v = B[i, j] * lomax_pdf(bl[pp], kc[j], kg[j])
            if e2:
                v *= r[m0] / rn * (sx + wxa)
            else:
                v *= sx
            zw[mz] = v; zk[mz] = 2; zp[mz] = l; tz += v; mz += 1
    xx = u1 * tz; acc = 0.0; s_ = mz - 1
    for a in range(mz):
        acc += zw[a]
        if xx <= acc:
            s_ = a; break
    lab[z] = zk[s_]; par[z] = zp[s_]
    if pinned:
        return
    tot = sx
    ext = eligible(mode, lab[z], nleg[z]) and wxa > 0.0
    if ext:
        tot += wxa
    xx = u2 * tot
    if ext and xx > sx:
        lab[x] = 3; par[x] = z; nant[z] += 1
        return
    acc = 0.0; s_ = mx - 1
    for a in range(mx):
        acc += wt[a]
        if xx <= acc:
            s_ = a; break
    lab[x] = kd[s_]; par[x] = wh[s_]
    if kd[s_] == 1:
        nleg[wh[s_]] += 1
    elif kd[s_] == 3:
        nant[wh[s_]] += 1


@njit(cache=False)
def pair_pass(t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, r, aq, ah, mode, comp,
              lab, par, nleg, nant, u):
    """Blocked Gibbs pass, after each sweep, over every pair (z, x): z a primary trade with legs, x a single trade
    (no legs, no anticipatory trades) 2-60 s before it. 'z evoked by x' and 'z exogenous, anticipated by x' are
    both likely while the single-site path between them (z exogenous and not anticipated, weight r_0) is not, so
    the sweep alone mixes slowly. The pairs are chosen from the times and from the legs / anticipatory trades of
    OTHER trades only, never from the current roles of z and x, and (z, x) is drawn from its exact joint conditional
    (z's role with x's summed out, then x's given z's): a valid Gibbs block update. u: uniforms (two per pair)."""
    N = t.shape[0]
    Rl = np.zeros(NLEG + 1)
    for n in range(NLEG):
        Rl[n] = (n + 1) * p[n + 1] / max(p[n], 1e-300)
    Ra = np.zeros(NANT + 1)
    for m in range(NANT):
        Ra[m] = (m + 1) * r[m + 1] / max(r[m], 1e-300)
    r0 = r[0]
    rn = 1.0
    if not comp:
        r0 = 1.0
        rn = r[0]
    MAXC = 4096
    wt = np.empty(MAXC); kd = np.empty(MAXC, np.int64); wh = np.empty(MAXC, np.int64)
    zw = np.empty(MAXC); zk = np.empty(MAXC, np.int64); zp = np.empty(MAXC, np.int64)
    nu = u.shape[0]; iu = 0
    for z in range(N):
        if nleg[z] == 0:
            continue
        for pp in range(bp[z], bp[z + 1]):
            x = bi[pp]; d = bl[pp]
            if d < LEAD_A:
                continue
            if d > LEAD_B:
                break                                          # bi lists earlier trades nearest first
            if nleg[x] > 0 or nant[x] > 0:
                continue
            pair_update(z, x, t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, Rl, Ra, r,
                        aq, ah, mode, r0, rn, lab, par, nleg, nant, u[iu % nu], u[(iu + 1) % nu],
                        wt, kd, wh, zw, zk, zp)
            iu += 2


@njit(cache=False)
def refresh_ffbs(cnt, E, grid, prior, pj, ua, ub, idx):
    """Markov-refresh factor on a log grid (per step keep with probability 1 - pj, else redraw from the prior), one
    path per row of cnt: Poisson counts cnt[r, s] with mean value * E[r, s] (E the exposure of the row's step).
    Forward filter, backward sample into idx. Returns (refreshes, sum of squared log values over draws, draws)."""
    R = cnt.shape[0]; nst = cnt.shape[1]; Q = grid.shape[0]
    lg = np.log(grid)
    F = np.empty((nst, Q))
    nref = 0.0; ss = 0.0; nd = 0.0
    for i in range(R):
        for s in range(nst):
            e = E[i, s]
            best = -1e300
            for a in range(Q):
                v = cnt[i, s] * lg[a] - grid[a] * e
                F[s, a] = v
                if v > best:
                    best = v
            for a in range(Q):
                F[s, a] = np.exp(F[s, a] - best)
        z = 0.0
        for a in range(Q):
            F[0, a] *= prior[a]; z += F[0, a]
        for a in range(Q):
            F[0, a] /= z
        for s in range(1, nst):
            z = 0.0
            for a in range(Q):
                F[s, a] *= (1.0 - pj) * F[s - 1, a] + pj * prior[a]; z += F[s, a]
            for a in range(Q):
                F[s, a] /= z
        x = ua[i, nst - 1]; acc = 0.0; cur = Q - 1
        for a in range(Q):
            acc += F[nst - 1, a]
            if x <= acc:
                cur = a; break
        idx[i, nst - 1] = cur
        for s in range(nst - 2, -1, -1):
            keep = (1.0 - pj) * F[s, cur]
            jump = pj * prior[cur]
            if ub[i, s] * (keep + jump) < jump:
                nref += 1.0; ss += lg[cur] ** 2; nd += 1.0
                x = ua[i, s]; acc = 0.0; nxt = Q - 1
                for a in range(Q):
                    acc += F[s, a]
                    if x <= acc:
                        nxt = a; break
                cur = nxt
            idx[i, s] = cur
        ss += lg[idx[i, 0]] ** 2; nd += 1.0
    return nref, ss, nd


class RefreshComponent:
    """One factor of the level, `rows` paths with one law: Markov refresh on a 37-point log grid, 60-s steps
    (keep the value or redraw it from a log-normal prior); log-sd and refresh rate re-estimated from the draws."""

    def __init__(self, rows, nst):
        self.grid = np.exp(np.linspace(-LOGR, LOGR, QL)); self.sig = 0.4; self.pj = DT / 1800.0
        self.idx = np.full((rows, nst), QL // 2, np.int64)

    def values(self):
        return self.grid[self.idx]

    def sample(self, cnt, E, rng):
        rows, nst = cnt.shape
        prior = np.exp(-0.5 * (np.log(self.grid) / self.sig) ** 2); prior /= prior.sum()
        nref, ss, nd = refresh_ffbs(cnt, E, self.grid, prior, self.pj, rng.uniform(size=(rows, nst)),
                                    rng.uniform(size=(rows, nst)), self.idx)
        self.sig = float(min(max(np.sqrt(ss / nd), 0.02), 1.5))
        self.pj = float(min(max(nref / (rows * (nst - 1)), 1e-6), 0.5))
        return self.values()

    def summary(self):
        return {"log_sd": round(self.sig, 3), "dwell_s": round(DT / self.pj, 1)}


class FactorLevel:
    """The reference's level model, the stated structure L_i(t) = C(t) D_i(t): one common factor path C and three
    instrument factor paths D_i (one law), mutually independent. Gibbs within the sweep: the D_i given C (exposure
    C phi_i DT, each instrument's own exogenous counts), then C given the D_i (exposure sum_i D_i phi_i DT, the
    summed counts). The split of a constant between C and D is fixed by the two priors; only the product enters."""
    name = "factor"
    component = RefreshComponent

    def __init__(self, nst):
        self.common = self.component(1, nst); self.idio = self.component(D, nst)

    def path(self):
        return self.common.values() * self.idio.values()

    def update(self, cnt, phi, sbin, rng):
        base = phi[:, sbin] * DT
        dv = self.idio.sample(cnt, base * self.common.values(), rng)
        cv = self.common.sample(cnt.sum(0, keepdims=True), (base * dv).sum(0, keepdims=True), rng)
        return cv * dv

    def summary(self):
        out = {f"common_{k}": v for k, v in self.common.summary().items()}
        out.update({f"instrument_{k}": v for k, v in self.idio.summary().items()})
        return out


class IndependentLevel(FactorLevel):
    """Control indep: three mutually independent instrument levels, no common factor (v1.0 reference)."""
    name = "indep"

    def __init__(self, nst):
        self.idio = self.component(D, nst)

    def path(self):
        return self.idio.values()

    def update(self, cnt, phi, sbin, rng):
        return self.idio.sample(cnt, phi[:, sbin] * DT, rng)

    def summary(self):
        return self.idio.summary()


class CommonLevel(FactorLevel):
    """Control common: one level shared by the three instruments, no instrument factor."""
    name = "common"

    def __init__(self, nst):
        self.common = self.component(1, nst)

    def path(self):
        return np.repeat(self.common.values(), D, 0)

    def update(self, cnt, phi, sbin, rng):
        cv = self.common.sample(cnt.sum(0, keepdims=True), (phi[:, sbin] * DT).sum(0, keepdims=True), rng)
        return np.repeat(cv, D, 0)

    def summary(self):
        return self.common.summary()


class FlatLevel:
    """No level (control nolevel): the exogenous rate is the daily profile alone."""
    name = "flat"

    def __init__(self, nst):
        self.nst = nst

    def path(self):
        return np.ones((D, self.nst))

    def update(self, cnt, phi, sbin, rng):
        return self.path()

    def summary(self):
        return {}


@njit(cache=False)
def kernel_negll(x, lags, expo):
    """Minus the profile log-likelihood of (log c, gamma) of one parent instrument (B profiled out, end-of-record
    censoring through expo = time left to the end for each parent) and its gradient."""
    c = np.exp(x[0]); g = x[1]
    n = lags.shape[0]
    sla = 0.0; ssa = 0.0
    for s in lags:
        a = 1.0 + s / c
        sla += np.log(a); ssa += s / a
    sn = 0.0; sng = 0.0; snc = 0.0
    for e in expo:
        xx = min(e, CUT)
        a = 1.0 + xx / c
        ag = a ** (-g)
        sn += 1.0 - ag
        sng += ag * np.log(a)
        snc += xx * ag / a
    F = n * np.log(g) - n * np.log(c) - (1.0 + g) * sla - n * np.log(sn)
    dg = n / g - sla - n * sng / sn
    dc = -n / c + (1.0 + g) / (c * c) * ssa + n * g / (c * c * sn) * snc
    out = np.empty(2)
    out[0] = -dc * c
    out[1] = -dg
    return -F, out


def kernel_mass(expo, c, g):
    """Expected number of evoked decisions per unit B of parents with remaining record time expo."""
    return float(np.sum(1.0 - (1.0 + np.minimum(expo, CUT) / c) ** (-g)) / (1.0 - (1.0 + CUT / c) ** (-g)))


def histo(x, lo, width, nb):
    hh = np.bincount(np.clip(((x - lo) / width).astype(np.int64), 0, nb - 1), minlength=nb).astype(float) + 0.5
    return hh / hh.sum()


def load(data_dir):
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rc = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rc["start"].iloc[0]), float(rc["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0
    c = tr["instrument"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable")
    return np.ascontiguousarray(t[o]), np.ascontiguousarray(c[o]), t0, t1


def fit(data_dir, sweeps=SWEEPS, seed=0, level_model=FactorLevel, mode=1, comp=True, count_fractions=False):
    """Stochastic EM. mode / comp select control variants (see eligible; comp=False drops the r_0 factor);
    count_fractions=True reports the shares of the sampled roles instead of Rao-Blackwellised probabilities."""
    rng = np.random.default_rng(seed)
    t, c, t0, t1 = load(data_dir)
    N = t.shape[0]; T = t1 - t0
    nst = int(np.ceil(T / DT))
    step = np.minimum((t // DT).astype(np.int64), nst - 1)
    hb = (((t + t0) % DAY) // 3600.0).astype(np.int64) % 24
    sbin = ((((np.arange(nst) + 0.5) * DT + t0) % DAY) // 3600.0).astype(np.int64) % 24
    expo = T - t
    bp, bi, bl, fp, fi, fl = neighbours(t)
    nby = np.bincount(c, minlength=D).astype(float)
    hw = (LEG_B - LEG_A) / HL; aw = (LEAD_B - LEAD_A) / HA

    B = np.full((D, D), 0.08); kc = np.full(D, 6.0); kg = np.full(D, 0.6)
    p = np.r_[0.7, np.full(NLEG, 0.3 / NLEG)]
    q = np.full((D, D), 1.0 / D); h = np.full(HL, 1.0 / HL)
    r = np.r_[0.5, np.full(NANT, 0.5 / NANT)]
    aq = np.full((D, D), 1.0 / D); ah = np.full(HA, 1.0 / HA)
    phi = np.repeat((0.35 * nby / T)[:, None], 24, 1)
    level = level_model(nst)
    lev = level.path()
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64)
    nleg = np.zeros(N, np.int64); nant = np.zeros(N, np.int64)
    pend = np.zeros(N); pant = np.zeros(N)
    burn = sweeps // 2
    pool = []
    acc = {k: 0.0 for k in ("A", "A_noinherit", "f", "f_noinherit", "a", "B")}
    nacc = 0
    for sw in range(sweeps):
        sweep(t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, r, aq, ah, mode, comp,
              lab, par, nleg, nant, rng.uniform(size=N), pend, pant)
        if mode > 0:
            pair_pass(t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, r, aq, ah, mode, comp,
                      lab, par, nleg, nant, rng.uniform(size=4 * N))
        # level and daily profile from the exogenous primary trades
        ex = lab == 0
        cnt = np.zeros((D, nst)); np.add.at(cnt, (c[ex], step[ex]), 1.0)
        lev = level.update(cnt, phi, sbin, rng)
        num = np.zeros((D, 24)); np.add.at(num, (c[ex], hb[ex]), 1.0)
        den = np.zeros((D, 24))
        for i in range(D):
            np.add.at(den[i], sbin, lev[i] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        # evocation: kernel per parent instrument, then B (half a pseudo-child per entry: no absorbing zero)
        ev = np.flatnonzero(lab == 2); pa = par[ev]; lg = t[ev] - t[pa]
        nev = np.zeros((D, D)); np.add.at(nev, (c[ev], c[pa]), 1.0)
        pool.append((c[pa], lg, nev))
        if len(pool) > POOL:
            pool.pop(0)
        plc = np.concatenate([x[0] for x in pool]); plg = np.concatenate([x[1] for x in pool])
        for j in range(D):
            sel = plc == j
            if sel.sum() < 5 * len(pool):
                continue
            res = minimize(kernel_negll, np.array([np.log(kc[j]), kg[j]]), args=(plg[sel], expo[c == j]), jac=True,
                           method="L-BFGS-B", bounds=[(np.log(C_LO), np.log(C_HI)), (G_LO, G_HI)],
                           options={"maxiter": 40})
            kc[j], kg[j] = float(np.exp(res.x[0])), float(res.x[1])
        mass = np.array([kernel_mass(expo[c == j], kc[j], kg[j]) for j in range(D)])
        B = (sum(x[2] for x in pool) / len(pool) + 0.5 / D) / np.maximum(mass[None, :], 1e-9)
        # bursts
        prim = (lab == 0) | (lab == 2)
        hp = np.bincount(np.minimum(nleg[prim], NLEG), minlength=NLEG + 1).astype(float) + 0.5
        p = hp / hp.sum()
        lgs = np.flatnonzero(lab == 1); lpr = par[lgs]
        qq = np.zeros((D, D)); np.add.at(qq, (c[lpr], c[lgs]), 1.0); qq += 0.5
        q = qq / qq.sum(1, keepdims=True)
        h = histo(t[lgs] - t[lpr], LEG_A, hw, HL)
        # anticipation
        if mode > 0:
            el = {1: (lab == 0) & (nleg > 0), 2: prim & (nleg > 0), 3: lab == 0}[mode]
            hr = np.bincount(np.minimum(nant[el], NANT), minlength=NANT + 1).astype(float) + 0.5
            r = hr / hr.sum()
            an = np.flatnonzero(lab == 3); za = par[an]
            aa = np.zeros((D, D)); np.add.at(aa, (c[za], c[an]), 1.0); aa += 0.5
            aq = aa / aa.sum(1, keepdims=True)
            lb = np.clip((np.log((t[za] - t[an]) / LEAD_A) / LQ).astype(np.int64), 0, HA - 1)
            ha = np.bincount(lb, minlength=HA).astype(float) + 0.5
            ah = ha / ha.sum()
        if sw >= burn:
            Ainh = nev.copy()
            evl = lgs[lab[lpr] == 2]                     # legs of evoked decisions: parent = their primary's parent
            np.add.at(Ainh, (c[evl], c[par[par[evl]]]), 1.0)
            acc["A"] = acc["A"] + Ainh / mass[None, :]
            acc["A_noinherit"] = acc["A_noinherit"] + nev / mass[None, :]
            acc["B"] = acc["B"] + B
            if count_fractions:
                endo = (lab == 2) | ((lab == 1) & (lab[np.maximum(par, 0)] == 2))
                acc["f"] = acc["f"] + np.bincount(c[endo], minlength=D) / nby
                acc["a"] = acc["a"] + np.bincount(c[lab == 3], minlength=D) / nby
            else:
                acc["f"] = acc["f"] + np.bincount(c, weights=pend, minlength=D) / nby
                acc["a"] = acc["a"] + np.bincount(c, weights=pant, minlength=D) / nby
            acc["f_noinherit"] = acc["f_noinherit"] + np.bincount(c[lab == 2], minlength=D) / nby
            nacc += 1
    est = {k: v / nacc for k, v in acc.items()}
    diag = dict(B=est["B"].round(5).tolist(), c=kc.round(3).tolist(), gamma=kg.round(4).tolist(),
                p=p.round(4).tolist(), q=q.round(3).tolist(), h=h.round(3).tolist(), r=r.round(4).tolist(),
                aq=aq.round(3).tolist(), ah=ah.round(3).tolist(), level=level.name, **level.summary(),
                roles=np.bincount(lab, minlength=4).tolist(),
                A_noinherit=est["A_noinherit"].round(5).tolist(), f_noinherit=est["f_noinherit"].round(5).tolist())
    return est, diag


def answer(est):
    """The output contract: non-negative matrix, fractions in [0, 1] summing to at most 1 per instrument."""
    A = np.where(est["A"] < 1e-4, 0.0, est["A"])
    f = np.clip(est["f"], 0.0, 1.0).round(6); a = np.clip(est["a"], 0.0, 1.0)
    a = np.minimum(a, 1.0 - f)                   # f already rounded: f + a <= 1 holds for the written values
    return {"branching_matrix": [[float(x) for x in row] for row in A.round(6)],
            "endogenous_fraction": [float(x) for x in f.round(6)],
            "anticipatory_fraction": [float(x) for x in np.floor(a * 1e6) / 1e6]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    est, _ = fit(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(answer(est), fh, indent=1)
