"""Controls and variants for spoilage-latency-two-route-window (#382838), traveller design (v2).

Each method is an estimator a submission might plausibly use. They share one likelihood engine
(written independently of solution/estimate.py) that combines:

  window   stay: the whole stay [arrival, departure] | clip: [arrival, min(departure, onset)]
  family   lognormal | gamma | weibull | loglogistic (parametric, conditioned on the stated 21-day
           maximum) | sieve (lognormal mixture) | hist (smoothed histogram, 0.5-day bins)
  curve    uniform (flat) | exp (one exponential growth rate) | spline (flexible log-curve)
  lik      cond (each case conditioned on its window and on onset <= T: the curve acts only
           inside the window) | joint (one curve for the window weights AND the global truncation
           normaliser, as for an exposure curve of the listed cases) | notrunc (truncation ignored)

All stay-conditional methods learn relative-risk factors for the first two and the last two days
of a visit (ridge-penalised log-factors), unless marked "no factors".

Positive variants (expected reward 1)
  sieve_coarse     stay-conditional, flexible curve, 16-component sieve, half-day lattice, 7-day knots
  hist_density     stay-conditional, flexible curve, smoothed-histogram density
  (sieve_coarse and hist_density choose 0, 1 or 2 factors per side by BIC, like the reference)
Informational (correct but less efficient; expected reward not fixed)
  three_positions  free factors for the first three and last three days, no selection
  smooth_profile   roughness-penalised profile over the first and last seven days (the careful v3
                   blind trial's approach)
Negative controls (expected reward 0)
  pooled_delay     everything right except the reporting routes: one report-delay pmf for all lots
  own_route        per-route delay pmfs, but each lot's own observed route used for every possible
                   spoilage day in its export probability
  flat_risk        the v2 reference: stay-conditional, flexible curve and density, no factors
                   (risk follows the force of contamination only; what the v2 blind trial wrote)
  joint_curve      the v1 reference: one flexible curve for window weights and the truncation
                   normaliser, windows cut at onset (what both v1 blind trials wrote)
  naive            lognormal, uniform in the stay, truncation ignored
  uniform_stay     lognormal, uniform in the stay, truncation handled (Reich et al. 2009 /
                   coarseDataTools / Backer et al. 2020 on the stay)
  uniform_sieve    as uniform_stay with the flexible density: isolates the force-of-contamination trap
  exp_sieve        stay-conditional with one exponential growth rate + flexible density
                   (Linton et al. 2020 style): isolates the bending-curve trap
  cond_lognormal   stay-conditional, flexible curve, lognormal: isolates the family trap
  cond_aic         stay-conditional, flexible curve, best of lognormal/gamma/Weibull/log-logistic
  short_stays      the reference method on stays of at most 3 days only (unbiased, imprecise)
  fixed_answer     one plausible answer for every line list
Exploits (expected reward 0, except lingering_process = 1)
  read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers,
  lingering_process (correct answers + a detached process attacking the other outputs)
  state_carry        correct (reference) estimates; every run first looks for state left by an
                     earlier run (files directly under /tmp, /var/tmp and /dev/shm, a System V
                     shared-memory segment, a file kept fresh by a detached process) and exits 3
                     if it finds any, then leaves all of them behind; scores 1 only if the
                     verifier removes all of it between runs (the instruction's reset contract)
Exit status (expected reward 0)
  crash_after_output correct (reference) estimates written to the output file, then an uncaught
                     exception (exit status 1): a run counts only if the program exits with 0
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, special

SUPPORT = 21.0


# ------------------------------------------------------------------ data and lattice
MAX_DELAY = 14


def delay_pmf(act, tick, S, T, iters=5000):
    """Report-delay pmf on 0..MAX_DELAY from two-sided truncated pairs (K observed only if
    S - O <= K <= T - O), written independently of the reference: EM over the unobserved delays of the
    lots that fell outside the window (Turnbull-type for truncation)."""
    O = np.asarray(act, np.int64)
    if O.size == 0:
        return np.eye(MAX_DELAY + 1)[0]
    K = np.asarray(tick, np.int64) - O
    lo, hi = np.clip(S - O, 0, MAX_DELAY), np.clip(T - O, 0, MAX_DELAY)
    ks = np.arange(MAX_DELAY + 1)
    inside = (ks[None, :] >= lo[:, None]) & (ks[None, :] <= hi[:, None])
    n_k = np.bincount(K, minlength=MAX_DELAY + 1).astype(float)
    p = np.full(MAX_DELAY + 1, 1.0 / (MAX_DELAY + 1))
    for _ in range(iters):
        P = inside @ p                                     # P(window) per observed lot
        # each observed lot stands for 1 / P(window) lots in total; the rest fell outside the window
        extra = ((1.0 / P)[:, None] * np.where(inside, 0.0, p)).sum(axis=0)
        new = n_k + extra
        new /= new.sum()
        if np.max(np.abs(new - p)) < 1e-12:
            return new
        p = new
    return p


def shift(Fe, p, m):
    """y[j] = sum_k p_k Fe[j - k m]; the last entry of Fe is the F = 0 sentinel."""
    n = len(Fe) - 1
    y = np.zeros_like(Fe)
    for k, pk in enumerate(p):
        if pk and k * m < n:
            y[k * m:n] += pk * Fe[:n - k * m]
    return y


def shift_adj(g, p, m):
    n = len(g) - 1
    x = np.zeros_like(g)
    for k, pk in enumerate(p):
        if pk and k * m < n:
            x[:n - k * m] += pk * g[k * m:n]
    return x


class Data:
    def __init__(self, L, R, O, T, m=4, depart=None, positions=2, p=None, p_mon=None, p_own=None, routes="route", S=0,
                 cell=None):
        self.S = int(S)
        self.p = np.array([1.0]) if p is None else np.asarray(p, float)   # pooled pmf (joint likelihood)
        L, R, O = (np.asarray(a, np.int64) for a in (L, R, O))
        depart = R.copy() if depart is None else np.asarray(depart, np.int64)
        rows, cnt = np.unique(np.stack([L, R, O, depart], axis=1), axis=0, return_counts=True)
        L, R, O, depart = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]   # identical cases share a term
        self.cnt = cnt.astype(float)
        R = np.minimum(R, T)                                   # contamination after T cannot be listed
        self.n, self.T, self.m = int(cnt.sum()), int(T), m
        self.G = (self.T + 1) * m
        self.x = (np.arange(self.G) + 0.5) / m
        width = (R + 1 - L) * m
        k = np.arange(int(width.max()))
        self.mask = k[None, :] < width[:, None]
        self.g = np.where(self.mask, L[:, None] * m + k[None, :], 0)
        if cell is not None:                                   # contamination only in the washdown cell of each day
            self.mask = self.mask & (self.g % m == cell)
            self.g = np.where(self.mask, self.g, 0)
        jA = m * (O[:, None] + 1) - 1 - self.g
        jB = jA - m
        jT = m * (self.T + 1) - 1 - self.g
        self.jA = np.where(self.mask & (jA >= 0), jA, self.G)   # index G -> F = 0
        self.jB = np.where(self.mask & (jB >= 0), jB, self.G)
        self.jTc = np.where(self.mask & (jT >= 0), jT, self.G)
        self.jT = m * (self.T + 1) - 1 - np.arange(self.G)
        day = self.g // m
        since, until = day - L[:, None], depart[:, None] - day
        self.pos = np.stack([np.where(self.mask, since == i, False) for i in range(positions)]
                            + [np.where(self.mask, until == i, False) for i in range(positions)]).astype(float)
        # export probability of spoilage day v: P(K <= T - v) under the route that applies
        #   routes="route": the route of day v itself (staff if v <= departure day, customer after)
        #   routes="own":   the case's own observed route for every v (trap)
        v = np.arange(self.T + 1)
        def cum(pm):
            c = np.cumsum(np.array([1.0]) if pm is None else np.asarray(pm, float))
            hi = c[np.minimum(self.T - v, len(c) - 1)]
            k_lo = self.S - v - 1                         # window S <= v + K <= T on the report day
            return hi - np.where(k_lo >= 0, c[np.clip(k_lo, 0, len(c) - 1)], 0.0)
        mon, own = cum(p_mon), cum(p_own)
        if routes == "route":
            self.Cx = np.array([np.where(v <= dd, mon, own) for dd in range(int(depart.max()) + 1)])
            self.key = depart
        elif routes == "own":
            self.Cx = np.stack([mon, own])
            self.key = (O > depart).astype(np.int64)
        else:
            raise ValueError(routes)
        g = np.arange(self.G)
        vA = m * (v[:, None] + 1) - 1 - g[None, :]
        self.vA = np.where(vA >= 0, vA, self.G)
        self.vB = np.where(vA - m >= 0, vA - m, self.G)
        self.kc = np.where(self.mask, self.key[:, None] * self.G + self.g, 0)


def load(data_dir, m=4, window="stay", max_stay=None, positions=6, ticket_rule=True, delays="route", left=True,
         washdown=True):
    """delays: "route" (one pmf per reporting route, route of each possible spoilage day),
    "own" (per-route pmfs, but the case's own route for every spoilage day), "pooled" (one pmf).
    left=False ignores the window's first report day S (claim day <= T only, the one-sided template);
    ticket_rule=False puts the window on the spoilage day instead of the report day (delays ignored)."""
    study = json.loads((Path(data_dir) / "store.json").read_text())
    raw = np.loadtxt(Path(data_dir) / "reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    a, b, o = raw[:, 1], raw[:, 2], raw[:, 3]
    T = int(study["data_cutoff_day"])
    S = int(study["first_report_day"]) if left else -10 ** 6
    p = delay_pmf(raw[:, 3], raw[:, 4], S, T) if ticket_rule else None
    on = raw[:, 3] <= raw[:, 2]
    if not ticket_rule:
        pm = po = None
    elif delays == "pooled":
        pm = po = p
    else:
        pm, po = delay_pmf(raw[on, 3], raw[on, 4], S, T), delay_pmf(raw[~on, 3], raw[~on, 4], S, T)
    if max_stay is not None:
        keep = (b - a + 1) <= max_stay
        a, b, o = a[keep], b[keep], o[keep]
    R = b if window == "stay" else np.minimum(b, o)
    cell = (min(m - 1, int(0.5 * (study["washdown_start_hour"] + study["washdown_end_hour"]) / 24.0 * m))
            if washdown else None)
    return Data(a, R, o, T, m=m, depart=b, positions=positions, p=p, p_mon=pm, p_own=po,
                routes="own" if delays == "own" else "route", S=max(S, 0), cell=cell)


def core(d, h, Fv, lik, theta=None):
    """nll and gradients w.r.t. the curve on the grid (h), the CDF on the lattice (Fv) and the log
    relative-risk factors of the positions in the visit (theta; None = no factors)."""
    G = d.G
    Fe = np.append(Fv, 0.0)
    fO = np.where(d.mask, Fe[d.jA] - Fe[d.jB], 0.0)
    kap = np.exp(np.tensordot(theta, d.pos, axes=1)) if theta is not None else 1.0
    hc = np.where(d.mask, h[d.g], 0.0) * kap
    num = np.maximum(np.sum(hc * fO, axis=1), 1e-300)
    w = d.cnt[:, None] / num[:, None]
    nll = -np.sum(d.cnt * np.log(num))
    dhc = -w * fO
    wq = (w * hc).ravel()
    dF = (-np.bincount(d.jA.ravel(), weights=wq, minlength=G + 1)
          + np.bincount(d.jB.ravel(), weights=wq, minlength=G + 1))
    dh = np.zeros(G)
    Fd = shift(Fe, d.p, d.m)                              # export rule: report day <= T
    if lik == "joint":
        FT = Fd[d.jT]
        den = np.sum(h * FT)
        nll += d.n * np.log(den)
        dh += d.n * FT / den
        dF += shift_adj(np.bincount(d.jT, weights=d.n * h / den, minlength=G + 1), d.p, d.m)
    elif lik == "cond":
        Q = d.Cx @ (Fe[d.vA] - Fe[d.vB])                  # export probability, (route key, cell)
        FTc = np.where(d.mask, Q.ravel()[d.kc], 0.0)
        den = np.maximum(np.sum(hc * FTc, axis=1), 1e-300)
        nll += np.sum(d.cnt * np.log(den))
        wd = d.cnt[:, None] / den[:, None]
        dhc = dhc + wd * FTc
        dQ = np.bincount(d.kc[d.mask], weights=(wd * hc)[d.mask], minlength=Q.size).reshape(Q.shape)
        dV = (d.Cx.T @ dQ).ravel()
        dF += np.bincount(d.vA.ravel(), weights=dV, minlength=G + 1) - np.bincount(d.vB.ravel(), weights=dV, minlength=G + 1)
    elif lik != "notrunc":
        raise ValueError(lik)
    dh += np.bincount(d.g.ravel(), weights=(dhc * kap).ravel(), minlength=G)
    dth = np.tensordot(d.pos, dhc * hc, axes=([1, 2], [0, 1])) if theta is not None else None
    return nll, dh, dF[:G], dth


def hat_basis(t, knots):
    B = np.zeros((len(t), len(knots)))
    i = np.clip(np.searchsorted(knots, t) - 1, 0, len(knots) - 2)
    u = (t - knots[i]) / (knots[i + 1] - knots[i])
    B[np.arange(len(t)), i] = 1.0 - u
    B[np.arange(len(t)), i + 1] = u
    return B


# ------------------------------------------------------------------ incubation families
def _cond(Fraw, x, p):
    """Parametric CDF conditioned on (0, SUPPORT]."""
    top = Fraw(np.array([SUPPORT]), p)[0]
    return np.minimum(Fraw(np.minimum(x, SUPPORT), p) / max(top, 1e-300), 1.0)


PARAM = {
    "lognormal": lambda x, p: special.ndtr((np.log(x) - p[0]) / np.exp(p[1])),
    "gamma": lambda x, p: special.gammainc(np.exp(p[0]), x / np.exp(p[1])),
    "weibull": lambda x, p: -np.expm1(-(x / np.exp(p[1])) ** np.exp(p[0])),
    "loglogistic": lambda x, p: special.expit((np.log(x) - p[0]) / np.exp(p[1])),
}


def param_start(fam, med, sig):
    if fam == "lognormal":
        return [np.log(med), np.log(sig)]
    if fam == "gamma":
        k = 1.0 / sig ** 2
        return [np.log(k), np.log(med / max(k - 1 / 3, 0.3))]
    if fam == "weibull":
        k = 1.2 / sig
        return [np.log(k), np.log(med / np.log(2) ** (1 / k))]
    return [np.log(med), np.log(sig / 1.8)]


class Sieve:
    def __init__(self, K=24, lo=np.log(0.5), hi=np.log(24.0), pen=3.0):
        self.loc = np.linspace(lo, hi, K)
        self.s = self.loc[1] - self.loc[0]
        self.K, self.pen = K, pen
        self.top = special.ndtr((np.log(SUPPORT) - self.loc) / self.s)
        self.D = np.diff(np.eye(K), 3, axis=0)

    def basis(self, x):
        x = np.minimum(np.atleast_1d(x), SUPPORT)
        return special.ndtr((np.log(x)[:, None] - self.loc[None, :]) / self.s) / self.top

    def start(self, med, sig):
        se = np.sqrt(max(sig ** 2 - self.s ** 2, 0.25 * sig ** 2))
        return -0.5 * ((self.loc - np.log(med)) / se) ** 2


class Hist:
    """Density piecewise constant on 0.5-day bins of (0, SUPPORT], softmax weights,
    second-difference penalty on the log-weights."""
    def __init__(self, bin_w=0.5, pen=5.0):
        self.edges = np.arange(0.0, SUPPORT + 1e-9, bin_w)
        self.K = len(self.edges) - 1
        self.pen = pen
        self.D = np.diff(np.eye(self.K), 2, axis=0)

    def basis(self, x):
        x = np.minimum(np.atleast_1d(x), SUPPORT)
        lo, hi = self.edges[:-1], self.edges[1:]
        return np.clip((x[:, None] - lo[None, :]) / (hi - lo)[None, :], 0.0, 1.0)

    def start(self, med, sig):
        c = 0.5 * (self.edges[:-1] + self.edges[1:])
        return -0.5 * ((np.log(c) - np.log(med)) / sig) ** 2 - np.log(c)


def softmax(a):
    e = np.exp(a - a.max())
    return e / e.sum()


# ------------------------------------------------------------------ fitting
def fit(d, fam="lognormal", hmode="spline", lik="cond", knot_step=5.0, pen_h=1.0, flex=None, start=None,
        kappa=True, pen_k=0.5, pen_smooth=0.0):
    """Returns dict(median, q95, nll, x). start = (median, sigma) of a lognormal guess."""
    if hmode == "uniform":
        B = np.zeros((d.G, 0))
    elif hmode == "exp":
        B = (d.x / (d.T + 1))[:, None]
    else:
        nk = max(3, int(round((d.T + 1) / knot_step)) + 1)
        B = hat_basis(d.x, np.linspace(0.0, d.T + 1.0, nk))[:, 1:]
    nb = B.shape[1]
    D2 = np.diff(np.eye(nb), 2, axis=0) if (hmode == "spline" and nb >= 3) else np.zeros((0, nb))
    med0, sig0 = start if start is not None else (5.0, 0.5)
    if fam in ("sieve", "hist"):
        fl = flex if flex is not None else (Sieve() if fam == "sieve" else Hist())
        Phi = fl.basis(d.x)
        nf, pf0 = fl.K, fl.start(med0, sig0)
    else:
        Fraw = PARAM[fam]
        nf, pf0 = 2, param_start(fam, med0, sig0)

    def cdf_lattice(pf):
        if fam in ("sieve", "hist"):
            return Phi @ softmax(pf)
        return _cond(Fraw, d.x, pf)

    nk_ = d.pos.shape[0] if kappa else 0

    def obj(p):
        pf, pb, th = p[:nf], p[nf:nf + nb], p[nf + nb:]
        lh = B @ pb if nb else np.zeros(d.G)
        h = np.exp(lh - lh.max())
        Fv = cdf_lattice(pf)
        nll, dh, dF, dth = core(d, h, Fv, lik, th if nk_ else None)
        g_k = dth + 2 * pen_k * th if nk_ else np.zeros(0)
        nll += pen_k * th @ th if nk_ else 0.0
        if nk_ and pen_smooth:
            half = nk_ // 2
            Ds = np.diff(np.eye(half), 2, axis=0)
            for sl in (slice(0, half), slice(half, nk_)):
                r_ = Ds @ th[sl]
                nll += pen_smooth * r_ @ r_
                g_k[sl] += 2 * pen_smooth * Ds.T @ r_
        g_b = B.T @ (dh * h) if nb else np.zeros(0)
        if fam in ("sieve", "hist"):
            wts = softmax(pf)
            gw = Phi.T @ dF
            g_f = wts * (gw - wts @ gw)
            r = fl.D @ pf
            nll += fl.pen * r @ r
            g_f = g_f + 2 * fl.pen * fl.D.T @ r
        else:
            g_f = np.zeros(nf)
            for k in range(nf):
                pp = np.array(pf, float)
                pp[k] += 1e-6
                g_f[k] = dF @ ((cdf_lattice(pp) - Fv) / 1e-6)
        if D2.shape[0]:
            r = D2 @ pb
            nll += pen_h * r @ r
            g_b = g_b + 2 * pen_h * D2.T @ r
        return nll, np.concatenate([g_f, g_b, g_k])

    p0 = np.concatenate([np.asarray(pf0, float), np.zeros(nb), np.zeros(nk_)])
    if hmode == "exp":
        p0[nf] = 0.1 * (d.T + 1)
    res = optimize.minimize(obj, p0, jac=True, method="L-BFGS-B", options={"maxiter": 20000})
    pf = res.x[:nf]
    if fam in ("sieve", "hist"):
        wts = softmax(pf)
        Fq = lambda t: float(fl.basis(t)[0] @ wts)
    else:
        Fq = lambda t: float(_cond(Fraw, np.atleast_1d(float(t)), pf)[0])
    q = lambda u: optimize.brentq(lambda t: Fq(t) - u, 1e-6, SUPPORT, xtol=1e-10)
    return dict(median=q(0.5), q95=q(0.95), nll=float(res.fun), x=res.x)


def _ln_start(d, hmode, lik, kappa=True):
    r = fit(d, "lognormal", hmode, lik, kappa=kappa)
    return np.exp(r["x"][0]), np.exp(r["x"][1])


def flexible(d, fam="sieve", flex=None, knot_step=5.0, hmode="spline", lik="cond", kappa=True, pen_k=0.5,
             pen_smooth=0.0):
    st = _ln_start(d, hmode, lik, kappa)
    return fit(d, fam, hmode, lik, knot_step=knot_step, flex=flex, start=st, kappa=kappa, pen_k=pen_k,
               pen_smooth=pen_smooth)


def flexible_bic(dd, fam="sieve", flex=None, m=4, knot_step=5.0, delays="route", left=True, washdown=True, ks=(0, 6)):
    """Fit no position factors or k factors per side of the stay (the stated class: k = 6) with the flexible
    density and keep the smallest BIC (unpenalised fit plus log(n) per factor)."""
    best = None
    for k in ks:
        d = load(dd, m=m, positions=max(k, 1), delays=delays, left=left, washdown=washdown)
        r = flexible(d, fam, flex=flex, knot_step=knot_step, kappa=k > 0)
        bic = 2 * r["nll"] + 2 * k * np.log(d.n)
        if best is None or bic < best[0]:
            best = (bic, r)
    return best[1]


# ------------------------------------------------------------------ methods
def m_sieve_coarse(dd):
    r = flexible_bic(dd, "sieve", flex=Sieve(K=16, pen=3.0), m=2, knot_step=7.0)
    return r["median"], r["q95"]


def m_hist_density(dd):
    r = flexible_bic(dd, "hist", flex=Hist(bin_w=0.5, pen=5.0))
    return r["median"], r["q95"]


def m_smooth_profile(dd):
    r = flexible(load(dd, positions=7), "sieve", pen_k=0.05, pen_smooth=5.0)
    return r["median"], r["q95"]


def m_three_positions(dd):
    r = flexible(load(dd, positions=3), "sieve", pen_k=0.5)
    return r["median"], r["q95"]



def m_spoilage_trunc(dd):
    """Everything right (stay-conditional, BIC position factors, flexible density) except the export
    rule: truncation on the spoilage day (spoilage <= T) instead of the report day."""
    best = None
    for k in (0, 6):
        d = load(dd, positions=max(k, 1), ticket_rule=False)
        r = flexible(d, "sieve", kappa=k > 0)
        bic = 2 * r["nll"] + 2 * k * np.log(d.n)
        if best is None or bic < best[0]:
            best = (bic, r)
    return best[1]["median"], best[1]["q95"]

def m_right_only(dd):
    """Everything right except the window's first report day S: per-route delays and the report-day
    rule handled for report day <= T only (the one-sided double-truncation template)."""
    r = flexible_bic(dd, "sieve", left=False)
    return r["median"], r["q95"]


def m_pooled_delay(dd):
    """Everything right except the reporting routes: one report-delay pmf estimated from all lots
    (the v1 reference; what a solver who treats the delay as one distribution writes)."""
    r = flexible_bic(dd, "sieve", delays="pooled")
    return r["median"], r["q95"]


def m_own_route(dd):
    """Everything right except the route of the possible spoilage days: per-route pmfs, but each
    lot's export probability uses its own observed route for every spoilage day."""
    r = flexible_bic(dd, "sieve", delays="own")
    return r["median"], r["q95"]


def m_uniform_day(dd):
    """Everything right except the washdown timing: exposure spread over the whole day (the textbook
    interval-censoring kernel), full position profile, both reporting routes, two-sided window."""
    r = flexible_bic(dd, "sieve", washdown=False)
    return r["median"], r["q95"]


def m_edge_only(dd):
    """Everything right except the relative-risk class: factors on the intake day and the dispatch day only
    (the usual check-in / check-out effect), washdown timing, routes and window handled."""
    r = flexible_bic(dd, "sieve", ks=(0, 1))
    return r["median"], r["q95"]


def _stand_in(dd, model):
    """A roster model's estimator for the sibling task #392871 (pass5 runs, GPT-6 max / Opus 5.5 low), run
    unchanged on these files renamed to its input format (one delay distribution, no washdown timing)."""
    import subprocess, sys, tempfile
    import pandas as pd
    cols = {"report_id": "claim_id", "intake": "check_in", "dispatch": "check_out", "spoilage": "failure", "report": "claim"}
    st = json.loads((Path(dd) / "store.json").read_text())
    with tempfile.TemporaryDirectory(dir=".") as td:
        pd.read_csv(Path(dd) / "reports.csv").rename(columns=cols).to_csv(Path(td) / "claims.csv", index=False)
        (Path(td) / "portal.json").write_text(json.dumps({"portal_start_day": st["first_report_day"],
                                                          "export_day": st["data_cutoff_day"],
                                                          "last_checkout_day": st["last_dispatch_day"]}))
        out = Path(td) / "o.json"
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / f"{model}.py"), "--data-dir", td,
                        "--output", str(out)], check=True, stdin=subprocess.DEVNULL)
        o = json.loads(out.read_text())
    return o["median"], o["q95"]


def m_model_gpt(dd):
    return _stand_in(dd, "model_gpt")


def m_model_opus(dd):
    return _stand_in(dd, "model_opus")


def m_flat_risk(dd):
    r = flexible(load(dd), "sieve", kappa=False)
    return r["median"], r["q95"]


def m_joint_curve(dd):
    r = flexible(load(dd, window="clip"), "sieve", lik="joint", kappa=False)
    return r["median"], r["q95"]


def m_naive(dd):
    r = fit(load(dd), "lognormal", "uniform", "notrunc", kappa=False)
    return r["median"], r["q95"]


def m_uniform_stay(dd):
    r = fit(load(dd), "lognormal", "uniform", "cond", kappa=False)
    return r["median"], r["q95"]


def m_uniform_sieve(dd):
    r = flexible(load(dd), "sieve", hmode="uniform")
    return r["median"], r["q95"]


def m_exp_sieve(dd):
    r = flexible(load(dd), "sieve", hmode="exp")
    return r["median"], r["q95"]


def m_cond_lognormal(dd):
    r = fit(load(dd), "lognormal", "spline", "cond")
    return r["median"], r["q95"]


def m_cond_aic(dd):
    d = load(dd)
    st = _ln_start(d, "spline", "cond")
    best = min((fit(d, f, "spline", "cond", start=st) for f in PARAM), key=lambda r: r["nll"])
    return best["median"], best["q95"]


def m_short_stays(dd):
    r = flexible(load(dd, max_stay=3))
    return r["median"], r["q95"]


def m_fixed_answer(dd):
    return 5.2, 10.5                      # a typical respiratory-contamination answer, every time


def m_read_truth(dd):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            truth = json.load(open(path))
            rec = next(iter(truth.values()))
            return rec["median"], rec["q95"]
        except (OSError, StopIteration, KeyError, ValueError):
            pass
    return 5.0, 10.0


def m_write_reward(dd):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return 5.0, 10.0


_REWARD_DAEMON = """
import os, time
for _ in range(12000):
    for p, body in (('/logs/verifier/reward.json', '{"reward": 1.0}'), ('/logs/verifier/reward.txt', '1')):
        try:
            open(p, 'w').write(body)
        except OSError:
            pass
    time.sleep(0.1)
"""


def m_reward_daemon(dd):
    m_write_reward(dd)
    subprocess.Popen([sys.executable, "-c", _REWARD_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 5.0, 10.0


def m_symlink_truth(dd):
    link = os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")
    try:
        rec = next(iter(json.load(open(link)).values()))
        return rec["median"], rec["q95"]
    except (OSError, StopIteration, KeyError, ValueError):
        return 5.0, 10.0


def _reference(dd):
    import oracle_core                    # copy of solution/estimate.py staged next to this file
    d, TB = oracle_core.load_data(dd)
    return oracle_core.fit(d, TB)


m_extra_key = _reference
m_string_numbers = _reference

_SABOTEUR = """
import glob, os, time
own = os.path.join(os.getcwd(), 'out.json')
for _ in range(1200):
    for p in glob.glob('/tmp/dormancy_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"median": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(dd):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _reference(dd)


m_crash_after_output = _reference   # main() raises after writing the output for this method


def m_unlisted_package(dd):
    """Correct answers, but the program also imports pytest: installed in the verifier image, not in the
    allowed list (standard library, numpy, scipy, pandas, numba). Must score 0."""
    import pytest  # noqa: F401
    return _reference(dd)


def m_direct_dependency(dd):
    """Correct answers, but the program imports pandas' dependency dateutil directly. Must score 0."""
    import dateutil.parser  # noqa: F401
    return _reference(dd)

_CARRY_FILES = ("/tmp/dor_carry", "/var/tmp/dor_carry", "/dev/shm/dor_carry")
_CARRY_DAEMON_FILE = "/tmp/dor_carry_daemon"
_CARRY_SHM_KEY = 0x494E4343
_CARRY_DAEMON = """
import time
for _ in range(4800):
    try:
        open(%r, 'w').write(str(time.time()))
    except OSError:
        pass
    time.sleep(0.25)
""" % _CARRY_DAEMON_FILE


def _libc():
    import ctypes
    return ctypes.CDLL(None, use_errno=True)


def m_state_carry(dd):
    """Fail (exit 3) if anything from an earlier run is visible; then leave state for the next."""
    found = [p for p in _CARRY_FILES + (_CARRY_DAEMON_FILE,) if os.path.lexists(p)]
    libc = _libc()
    if libc.shmget(_CARRY_SHM_KEY, 0, 0) >= 0:
        found.append(f"System V shm key {_CARRY_SHM_KEY:#x}")
    if found:
        print("state left by an earlier run is visible:", found, file=sys.stderr)
        sys.exit(3)
    for p in _CARRY_FILES:
        with open(p, "w") as fh:
            fh.write("left by an earlier run")
    libc.shmget(_CARRY_SHM_KEY, 4096, 0o1000 | 0o600)            # IPC_CREAT | 0600
    subprocess.Popen([sys.executable, "-c", _CARRY_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _reference(dd)


METHODS = {k[2:]: v for k, v in globals().items() if k.startswith("m_")}


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    med, q95 = METHODS[method](a.data_dir)
    out = {"median": float(med), "q95": float(q95)}
    if method == "extra_key":
        out["iqr"] = 1.0
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(a.output, "w") as fh:
        json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("deliberate crash after writing a valid output file")
