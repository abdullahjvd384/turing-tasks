"""Reference estimator for informed-trade-reflexivity.

Latent structure sampled by the estimator (every trade gets one role per sweep):
  0  primary trade of an exogenous decision: Cox process, rate L_i(t) phi_i(hour), L_i = C D_i (a common factor
     times an instrument factor, each a Markov refresh process on a 37-point log grid with 60-s steps) and phi_i a
     24-bin daily profile;
  1  leg: a later trade 0.01-2 s after an earlier primary trade of its decision; legs never lead legs; a primary
     with n legs gains one with weight (n + 1) p_{n+1} / p_n q h (Janossy ratio of the burst: p the unrestricted
     size law, n <= 15; q the leg-instrument matrix; h an 8-bin delay histogram), shared by both causes;
  2  primary trade of an evoked decision, parent an earlier trade within 600 s: weight w_z BX[i][j] g_j(lag), where
     z is the CAUSE of the parent (0 exogenous, 1 endogenous), w_0 = 1, w_1 = kappa, and g_j the stated truncated
     power law (c_j in [2, 20] s, gamma_j in [0.4, 0.9]).
Cause inheritance: a leg has its primary trade's cause, so the cause of a whole decision is decided by its primary.
Because a parent's fertility depends on its cause, the conditional of a primary trade's role carries, for every
trade m of its decision, the factor  prod_i (w_z BX[i][c_m])^{n_i(m)} exp(-w_z BX[i][c_m] G_m)  (n_i(m) the
instrument-i decisions currently evoked by m, G_m its kernel mass inside the record): changing the role of one
primary trade flips the cause of every trade of its decision and re-prices all of their evoked decisions.

Fit: stochastic EM (Celeux and Diebolt 1985). Each sweep: a Gibbs pass over the roles in time order, forward
filtering / backward sampling (Carter and Kohn 1994) of the four factor paths from the exogenous primary trades,
then the M-step: (c_j, gamma_j) by the exact truncated likelihood with BX profiled out, BX and kappa jointly
(closed-form alternation), p, q, h, the profile and the factor laws. Averages over the second half of the sweeps:
  A_X[i][j] = (instrument-i endogenous trades -- evoked primary trades and the legs of their decisions -- whose
              parent is of instrument j) / (kernel mass of the exogenous instrument-j parents + kappa x that of the
              endogenous ones),
  kappa, and the endogenous fraction as the Rao-Blackwellised probability that a trade is endogenous.
Approximations (sizes in the README): bursts are capped at 15 legs, legs are matched on millisecond-rounded times
with a 1.5-ms margin on the window, the level lives on a 60-s, 37-point grid. Fixed seed: deterministic output.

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
LEG_A, LEG_B = 0.0085, 2.0015          # recorded leg delays (true window 0.01-2 s, times rounded to 1 ms)
NLEG = 15
HL = 8
DT = 10.0
QL = 49
LOGR = 4.0
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9
K_LO, K_HI = 0.01, 1.0
SWEEPS = 300
MAXM = 64                              # largest decision handled by the cause flip (1 primary + NLEG legs < 64)


@njit(cache=False)
def neighbours(t):
    """Earlier trades within CUT (CSR, nearest first, with lags) and, per trade, the end of its leg window."""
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
    fe = np.empty(N, np.int64)
    e = 0
    for k in range(N):
        if e <= k:
            e = k + 1
        while e < N and t[e] - t[k] <= LEG_B:
            e += 1
        fe[k] = e
    return bp, bi, bl, fe


@njit(cache=False)
def lomax_pdf(s, c, g):
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    return g / (c * z) * (1.0 + s / c) ** (-1.0 - g)


@njit(cache=False)
def lomax_mass(x, c, g):
    """Kernel mass of a parent with x seconds of record left (end-of-record censoring)."""
    if x >= CUT:
        return 1.0
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    return (1.0 - (1.0 + x / c) ** (-g)) / z


@njit(cache=False)
def fertility(m, z, c, nch, gm, BX, kap):
    """log of prod_i (w_z BX[i][c_m])^{nch[m, i]} exp(-w_z BX[i][c_m] gm[m])."""
    w = kap if z == 1 else 1.0
    j = c[m]; v = 0.0
    for i in range(D):
        b = w * BX[i, j]
        if nch[m, i] > 0:
            v += nch[m, i] * np.log(max(b, 1e-300))
        v -= b * gm[m]
    return v


@njit(cache=False)
def sweep(t, c, step, hb, bp, bi, bl, fe, lev, phi, BX, kap, kc, kg, p, q, h, gm, bursts, inherit,
          lab, par, nleg, nch, cause, u, pend):
    """One Gibbs pass over the roles in time order. pend receives the probability, under the full conditional of
    each trade, that the trade is endogenous (Rao-Blackwellised fraction)."""
    N = t.shape[0]
    hw = (LEG_B - LEG_A) / HL
    R = np.zeros(NLEG + 1)
    for n in range(NLEG):
        R[n] = (n + 1) * p[n + 1] / max(p[n], 1e-300)
    MAXC = 8192
    lw = np.empty(MAXC); kd = np.empty(MAXC, np.int64); wh = np.empty(MAXC, np.int64); zc = np.empty(MAXC, np.int64)
    mem = np.empty(MAXM, np.int64)
    for k in range(N):
        i = c[k]
        if lab[k] == 1:
            nleg[par[k]] -= 1
        elif lab[k] == 2:
            nch[par[k], i] -= 1
        nm = 1; mem[0] = k
        if nleg[k] > 0 and inherit:
            for x in range(k + 1, fe[k]):
                if lab[x] == 1 and par[x] == k and nm < MAXM:
                    mem[nm] = x; nm += 1
        lead = nleg[k] > 0
        f0 = 0.0; f1 = 0.0
        for a in range(nm):
            f0 += fertility(mem[a], 0, c, nch, gm, BX, kap)
            f1 += fertility(mem[a], 1, c, nch, gm, BX, kap)
        # a single-trade primary pays log p_0 (no legs); for a primary that leads legs the burst factor is the same
        # for every option and cancels
        p0 = 0.0
        if not lead:
            p0 = np.log(max(p[0], 1e-300))
        m = 0
        lw[m] = np.log(max(lev[i, step[k]] * phi[i, hb[k]], 1e-300)) + p0 + f0
        kd[m] = 0; wh[m] = -1; zc[m] = 0; m += 1
        for pp in range(bp[k], bp[k + 1]):
            if m >= MAXC - 2:
                break
            l = bi[pp]; s = bl[pp]; j = c[l]
            w = kap if cause[l] == 1 else 1.0
            b = w * BX[i, j]
            if b > 0.0:
                lw[m] = np.log(b * lomax_pdf(s, kc[j], kg[j])) + p0 + f1
                kd[m] = 2; wh[m] = l; zc[m] = 1; m += 1
            if bursts and (not lead) and s >= LEG_A and s <= LEG_B and lab[l] != 1 and nleg[l] < NLEG:
                bb = min(int((s - LEG_A) / hw), HL - 1)
                v = R[nleg[l]] * q[j, i] * h[bb] / hw
                if v > 0.0:
                    z = cause[l] if inherit else 0
                    lw[m] = np.log(v) + (f1 if z == 1 else f0)
                    kd[m] = 1; wh[m] = l; zc[m] = z; m += 1
        top = lw[0]
        for r in range(1, m):
            if lw[r] > top:
                top = lw[r]
        tot = 0.0; ten = 0.0
        for r in range(m):
            v = np.exp(lw[r] - top); lw[r] = v; tot += v
            if zc[r] == 1:
                ten += v
        pend[k] = ten / tot
        x = u[k] * tot; acc = 0.0; s_ = m - 1
        for r in range(m):
            acc += lw[r]
            if x <= acc:
                s_ = r; break
        lab[k] = kd[s_]; par[k] = wh[s_]; cause[k] = zc[s_]
        if kd[s_] == 1:
            nleg[wh[s_]] += 1
        elif kd[s_] == 2:
            nch[wh[s_], i] += 1
        for a in range(1, nm):
            cause[mem[a]] = cause[k]


@njit(cache=False)
def refresh_ffbs(cnt, E, grid, prior, pj, ua, ub, idx):
    """Markov-refresh factor on a log grid (each step keeps its value with probability 1 - pj, else redraws it from
    the prior); one path per row; Poisson counts cnt[r, s] with mean value x E[r, s]. Forward filter, backward
    sample into idx. Returns (refreshes, sum of squared log values over draws, draws)."""
    R = cnt.shape[0]; nst = cnt.shape[1]; Q = grid.shape[0]
    lg = np.log(grid)
    F = np.empty((nst, Q))
    nref = 0.0; ss = 0.0; nd = 0.0
    for r in range(R):
        for s in range(nst):
            e = E[r, s]; best = -1e300
            for a in range(Q):
                v = cnt[r, s] * lg[a] - grid[a] * e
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
        x = ua[r, nst - 1]; acc = 0.0; cur = Q - 1
        for a in range(Q):
            acc += F[nst - 1, a]
            if x <= acc:
                cur = a; break
        idx[r, nst - 1] = cur
        for s in range(nst - 2, -1, -1):
            keep = (1.0 - pj) * F[s, cur]; jump = pj * prior[cur]
            if ub[r, s] * (keep + jump) < jump:
                nref += 1.0; ss += lg[cur] ** 2; nd += 1.0
                x = ua[r, s]; acc = 0.0; nxt = Q - 1
                for a in range(Q):
                    acc += F[s, a]
                    if x <= acc:
                        nxt = a; break
                cur = nxt
            idx[r, s] = cur
        ss += lg[idx[r, 0]] ** 2; nd += 1.0
    return nref, ss, nd


class Refresh:
    """`rows` factor paths with one law: Markov refresh on a 37-point log grid, 60-s steps; log-sd and refresh
    rate re-estimated from the sampled paths."""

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
    """The stated level L_i = C D_i: one common path C and three instrument paths D_i with one law, mutually
    independent. Within a sweep: the D_i given C, then C given the D_i (only the product is identified; the priors
    fix the split of a constant)."""
    name = "factor"
    component = Refresh

    def __init__(self, nst):
        self.common = self.component(1, nst); self.own = self.component(D, nst)

    def path(self):
        return self.common.values() * self.own.values()

    def update(self, cnt, phi, sbin, rng):
        base = phi[:, sbin] * DT
        dv = self.own.sample(cnt, base * self.common.values(), rng)
        cv = self.common.sample(cnt.sum(0, keepdims=True), (base * dv).sum(0, keepdims=True), rng)
        return cv * dv

    def summary(self):
        out = {f"C_{k}": v for k, v in self.common.summary().items()}
        out.update({f"D_{k}": v for k, v in self.own.summary().items()})
        return out


@njit(cache=False)
def kernel_negll(x, lags, expo_x, expo_n, kap):
    """Minus the log-likelihood of (log c, gamma) of one parent instrument with BX profiled out:
    sum log g(lags) - n log(E_X + kappa E_N), E_z the censored kernel masses of the parents of cause z."""
    c = np.exp(x[0]); g = x[1]
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    v = 0.0
    for s in lags:
        v += np.log(g / (c * z)) - (1.0 + g) * np.log(1.0 + s / c)
    ex = 0.0
    for e in expo_x:
        ex += lomax_mass(e, c, g)
    en = 0.0
    for e in expo_n:
        en += lomax_mass(e, c, g)
    return -(v - lags.shape[0] * np.log(max(ex + kap * en, 1e-300)))


@njit(cache=False)
def masses(expo, c, kc, kg):
    out = np.empty(expo.shape[0])
    for k in range(expo.shape[0]):
        out[k] = lomax_mass(expo[k], kc[c[k]], kg[c[k]])
    return out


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


def damping_mstep(n, ex, en, kap):
    """BX and kappa maximising sum_{z,i,j} n[z,i,j] log(w_z BX[i,j]) - BX[i,j] (ex[j] + kappa en[j]) (closed-form
    alternation; half a pseudo-child per entry keeps BX off an absorbing zero)."""
    tot = n[0] + n[1] + 0.5 / D
    for _ in range(30):
        BX = tot / np.maximum(ex + kap * en, 1e-9)[None, :]
        kap = float(np.clip(n[1].sum() / max((BX * en[None, :]).sum(), 1e-12), K_LO, K_HI))
    return BX, kap


def damping_draw(n, ex, en, kap, rng):
    """One Gibbs draw of BX and kappa from their conditional Gamma posteriors (flat-ish Gamma(0.5 / D, 0) priors
    on BX, Gamma(1, 0) on kappa truncated to [K_LO, K_HI]); used by the Bayesian comparator, not the reference."""
    BX = rng.gamma(n[0] + n[1] + 0.5 / D) / np.maximum(ex + kap * en, 1e-9)[None, :]
    for _ in range(20):
        k = rng.gamma(n[1].sum() + 1.0) / max((BX * en[None, :]).sum(), 1e-12)
        if K_LO <= k <= K_HI:
            return BX, float(k)
    return BX, float(np.clip(k, K_LO, K_HI))


def fit(data_dir, sweeps=SWEEPS, seed=0, level_model=FactorLevel, fert="damped", bursts=True, inherit=True,
        count_fractions=False, draw=False):
    """fert: 'damped' (the stated model: kappa estimated), 'shared' (kappa fixed at 1) or 'firstgen' (kappa fixed
    near 0: only exogenous trades evoke). bursts=False: no legs; inherit=False: legs always exogenous.
    count_fractions: report the shares of the sampled causes instead of Rao-Blackwellised probabilities;
    draw: draw BX and kappa from their conditionals (data-augmentation Gibbs) instead of the M-step."""
    rng = np.random.default_rng(seed)
    t, c, t0, t1 = load(data_dir)
    N = t.shape[0]; T = t1 - t0
    nst = int(np.ceil(T / DT))
    step = np.minimum((t // DT).astype(np.int64), nst - 1)
    hb = (((t + t0) % DAY) // 3600.0).astype(np.int64) % 24
    sbin = ((((np.arange(nst) + 0.5) * DT + t0) % DAY) // 3600.0).astype(np.int64) % 24
    expo = T - t
    bp, bi, bl, fe = neighbours(t)
    nby = np.bincount(c, minlength=D).astype(float)
    hw = (LEG_B - LEG_A) / HL

    BX = np.full((D, D), 0.1); kap = {"damped": 0.5, "shared": 1.0, "firstgen": K_LO}[fert]
    kc = np.full(D, 6.0); kg = np.full(D, 0.6)
    p = np.r_[0.7, np.full(NLEG, 0.3 / NLEG)]
    q = np.full((D, D), 1.0 / D); h = np.full(HL, 1.0 / HL)
    phi = np.repeat((0.35 * nby / T)[:, None], 24, 1)
    level = level_model(nst)
    lev = level.path()
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64)
    nleg = np.zeros(N, np.int64); nch = np.zeros((N, D), np.int64); cause = np.zeros(N, np.int64)
    pend = np.zeros(N)
    gm = masses(expo, c, kc, kg)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accK = 0.0; accF = np.zeros(D); nacc = 0
    for sw in range(sweeps):
        sweep(t, c, step, hb, bp, bi, bl, fe, lev, phi, BX, kap, kc, kg, p, q, h, gm, bursts, inherit,
              lab, par, nleg, nch, cause, rng.uniform(size=N), pend)
        # level and daily profile from the exogenous primary trades
        ex = lab == 0
        cnt = np.zeros((D, nst)); np.add.at(cnt, (c[ex], step[ex]), 1.0)
        lev = level.update(cnt, phi, sbin, rng)
        num = np.zeros((D, 24)); np.add.at(num, (c[ex], hb[ex]), 1.0)
        den = np.zeros((D, 24))
        for i in range(D):
            np.add.at(den[i], sbin, lev[i] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        # evocation: kernel per parent instrument (BX profiled out), then BX and kappa
        ev = np.flatnonzero(lab == 2); pa = par[ev]; lg = t[ev] - t[pa]
        for j in range(D):
            sel = c[pa] == j
            if sel.sum() < 5:
                continue
            mx = (c == j) & (cause == 0); mn = (c == j) & (cause == 1)
            res = minimize(kernel_negll, np.array([np.log(kc[j]), kg[j]]),
                           args=(lg[sel], expo[mx], expo[mn], kap), method="L-BFGS-B",
                           bounds=[(np.log(C_LO), np.log(C_HI)), (G_LO, G_HI)], options={"maxiter": 40})
            kc[j], kg[j] = float(np.exp(res.x[0])), float(res.x[1])
        gm = masses(expo, c, kc, kg)
        ex_m = np.bincount(c[cause == 0], weights=gm[cause == 0], minlength=D)
        en_m = np.bincount(c[cause == 1], weights=gm[cause == 1], minlength=D)
        nz = np.zeros((2, D, D)); np.add.at(nz, (cause[pa], c[ev], c[pa]), 1.0)
        if fert == "damped" and draw:
            BX, kap = damping_draw(nz, ex_m, en_m, kap, rng)
        elif fert == "damped":
            BX, kap = damping_mstep(nz, ex_m, en_m, kap)
        else:
            BX = (nz[0] + nz[1] + 0.5 / D) / np.maximum(ex_m + kap * en_m, 1e-9)[None, :]
        # bursts
        if bursts:
            prim = lab != 1
            hp = np.bincount(np.minimum(nleg[prim], NLEG), minlength=NLEG + 1).astype(float) + 0.5
            p = hp / hp.sum()
            lgs = np.flatnonzero(lab == 1); lpr = par[lgs]
            qq = np.zeros((D, D)); np.add.at(qq, (c[lpr], c[lgs]), 1.0); qq += 0.5
            q = qq / qq.sum(1, keepdims=True)
            h = histo(t[lgs] - t[lpr], LEG_A, hw, HL)
        else:
            p = np.r_[1.0, np.zeros(NLEG)]; lgs = np.zeros(0, np.int64); lpr = lgs
        if sw >= burn:
            ntr = nz.copy()
            if inherit and len(lgs):
                evl = lgs[lab[lpr] == 2]               # legs of evoked decisions: parent = their primary's parent
                gp = par[par[evl]]
                np.add.at(ntr, (cause[gp], c[evl], c[gp]), 1.0)
            accA += (ntr[0] + ntr[1]) / np.maximum(ex_m + kap * en_m, 1e-9)[None, :]
            accK += kap
            if count_fractions:
                accF += np.bincount(c, weights=cause.astype(float), minlength=D) / nby
            else:
                accF += np.bincount(c, weights=pend, minlength=D) / nby
            nacc += 1
    est = {"A": accA / nacc, "kappa": accK / nacc, "f": accF / nacc}
    diag = dict(BX=BX.round(5).tolist(), c=kc.round(3).tolist(), gamma=kg.round(4).tolist(), p=p.round(4).tolist(),
                q=q.round(3).tolist(), h=h.round(3).tolist(), level=level.name, **level.summary(),
                roles=np.bincount(lab, minlength=3).tolist(), endo_share=float(cause.mean()))
    return est, diag


def answer(est):
    """The output contract: non-negative matrix, damping in [0, 1], fractions in [0, 1]."""
    A = np.where(est["A"] < 1e-4, 0.0, est["A"])
    return {"response_matrix": [[float(x) for x in row] for row in A.round(6)],
            "damping": float(np.clip(round(est["kappa"], 6), 0.0, 1.0)),
            "endogenous_fraction": [float(x) for x in np.clip(est["f"], 0.0, 1.0).round(6)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    est, _ = fit(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(answer(est), fh, indent=1)
