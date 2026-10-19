"""Reference estimator for plant-disease-latency-surveillance-window (plant-health reports traced to a service
nursery that used a contaminated irrigation supply).

usage: python3 estimate.py --data-dir <DIR> --output <FILE>

Penalised maximum likelihood of the symptom day given the stay, with infection placed at the nursery's daily
irrigation time, a free relative-risk factor for each of the first six and last six days of the stay, and the
surveillance database window (S <= report day <= T) handled through the estimated report-delay distribution.

Model
  * a reported plant was exposed in the nursery during its stay [arrival, dispatch + 1); the stay was
    chosen independently of the exposure, so given the stay the exposure time has density proportional
    to lam(t) * kappa(position of the day in the stay), where lam is the nursery's exposure intensity and
    kappa the relative risk of the stay day (NOT the exposure curve of the reported plants, which also
    reflects how many plants were in the nursery);
  * infection is possible only during the daily irrigation window (nursery.json), a two-hour window centred on
    a lattice point of the day, so each stay day contributes one exposure point at that time of day (not
    exposure spread uniformly over the day, the textbook interval-censoring default);
  * log lam is piecewise linear with knots every KNOT_STEP days (second-difference penalty);
  * kappa = arrival factor(days since arrival) x dispatch factor(days until dispatch), each 1 from the
    seventh day on: twelve free log factors (light ridge penalty), the whole stated class;
  * latent periods have density f, a mixture of SIEVE_K lognormal components at fixed log-locations,
    each truncated to the stated 21-day maximum, with free weights (third-difference penalty on the
    log-weights, so the unpenalised shape is lognormal-like);
  * report delay K = report - symptom (whole days, 0..14, independent of everything else). A plant is
    in the export only if S <= symptom + K <= T, so K is observed only within [S - symptom, T - symptom]
    (two-sided truncation). Its distribution p is the nonparametric maximum-likelihood estimate from the
    reported pairs: the fixed point p_k = n_k / sum_i 1{k in I_i} / P(I_i), I_i = [S - O_i, T - O_i];
  * the window makes each plant's likelihood conditional on S <= symptom + K <= T given its stay: the
    normaliser is sum_k p_k [F(T + 1 - k - e) - F(S - k - e)].

Likelihood of the reported plants (days are [d, d + 1) intervals; w = lam * kappa):
  prod_i  int w(e) [F(O_i + 1 - e) - F(O_i - e)] de  /  int w(e) sum_k p_k [F(T + 1 - k - e) - F(S - k - e)] de
(the factor p_{K_i} of each plant's own report delay does not involve f and drops out). Arrival
volumes, the stay-length distribution and the quarantine selection cancel. Integrals use the midpoint rule
on a 1/M-day lattice; every CDF argument falls on the grid x_j = (j + 0.5)/M, so F is evaluated once per
call. Identical (arrival, dispatch, symptom) plants share one term. Analytic gradients, L-BFGS-B,
started from a lognormal fit without position factors.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import optimize, special

M = 4                       # lattice points per day
KNOT_STEP = 5.0             # days between knots of log lam
PEN_H = 1.0                 # penalty on second differences of log lam at the knots
SIEVE_K = 24                # lognormal components of the latency density
SIEVE_LO, SIEVE_HI = np.log(0.5), np.log(24.0)
PEN_F = 3.0                 # penalty on third differences of the component log-weights
SUPPORT = 21.0              # stated maximum latency period (days)
PEN_K = 0.5                 # ridge penalty on the log relative-risk factors (shrinks them toward 1)
SPAN = 6                    # free relative-risk factors: the first SPAN and the last SPAN days of a stay
selected = None             # the factor rows fitted in the last call (diagnostic only)


class ReportList:
    def __init__(self, arrival, dispatch, symptom, T, p=None, S=0, cell=None):
        self.p = np.array([1.0]) if p is None else np.asarray(p, float)
        self.S = int(S)
        rows = np.stack([np.asarray(v, np.int64) for v in (arrival, dispatch, symptom)], axis=1)
        rows, cnt = np.unique(rows, axis=0, return_counts=True)   # identical plants share one term
        a, b0, o = rows[:, 0], rows[:, 1], rows[:, 2]
        self.cnt = cnt.astype(float)
        b = np.minimum(b0, T)                             # exposure after day T cannot be reported
        self.n, self.T = int(cnt.sum()), int(T)
        self.G = (self.T + 1) * M
        self.x = (np.arange(self.G) + 0.5) / M            # exposure grid == CDF lattice
        width = (b + 1 - a) * M
        k = np.arange(int(width.max()))
        self.mask = k[None, :] < width[:, None]
        self.g = np.where(self.mask, a[:, None] * M + k[None, :], 0)
        if cell is not None:                               # infection only in the irrigation cell of each day
            self.mask = self.mask & (self.g % M == cell)
            self.g = np.where(self.mask, self.g, 0)
        jA = M * (o[:, None] + 1) - 1 - self.g            # lattice index of O + 1 - e (< 0: F = 0)
        jB = jA - M                                        # lattice index of O - e
        jT = M * (self.T + 1) - 1 - self.g                # lattice index of T + 1 - e
        self.jA = np.where(self.mask & (jA >= 0), jA, self.G)
        self.jB = np.where(self.mask & (jB >= 0), jB, self.G)
        self.jT = np.where(self.mask & (jT >= 0), jT, self.G)
        jS = M * self.S - 1 - self.g                      # lattice index of S - e (< 0: F = 0)
        self.jS = np.where(self.mask & (jS >= 0), jS, self.G)
        day = self.g // M                                  # calendar day of each lattice cell
        since, until = day - a[:, None], b0[:, None] - day  # position counted from arrival / dispatch
        # position indicators: day k after arrival (rows 0..SPAN-1) and day k before dispatch
        # (rows SPAN..2*SPAN-1); k = 0 is the arrival / dispatch day itself
        self.pos_all = np.stack([np.where(self.mask, since == k, False) for k in range(SPAN)]
                                + [np.where(self.mask, until == k, False) for k in range(SPAN)]
                                ).astype(float)


MAX_DELAY = 14              # report delays are whole days in 0..MAX_DELAY


def delay_pmf(symptom, report, S, T, iters=5000, tol=1e-12):
    """Report-delay distribution p_0..p_MAX_DELAY from two-sided truncated pairs: K = report - symptom is
    observed only if S - O <= K <= T - O. Nonparametric maximum likelihood (truncation only, no
    censoring): the stationarity condition gives the fixed point p_k = n_k / sum_i 1{k in I_i} / P(I_i),
    iterated from the empirical distribution until it stops moving."""
    O = np.asarray(symptom, np.int64)
    k_obs = np.asarray(report, np.int64) - O
    if k_obs.min() < 0 or k_obs.max() > MAX_DELAY:
        raise ValueError("report delays must lie in 0..%d days" % MAX_DELAY)
    lo = np.clip(S - O, 0, MAX_DELAY)
    hi = np.clip(T - O, 0, MAX_DELAY)
    ks = np.arange(MAX_DELAY + 1)
    # plants sharing a symptom day share a window: group them
    (wlo, whi), cnt = np.unique(np.stack([lo, hi]), axis=1, return_counts=True)
    inside = (ks[None, :] >= wlo[:, None]) & (ks[None, :] <= whi[:, None])
    n_k = np.bincount(k_obs, minlength=MAX_DELAY + 1).astype(float)
    p = n_k / n_k.sum()
    for _ in range(iters):
        P = inside @ p
        denom = (cnt / P) @ inside
        new = n_k / np.maximum(denom, 1e-300)
        new /= new.sum()
        if np.max(np.abs(new - p)) < tol:
            p = new
            break
        p = new
    return p


def _shift_sum(Fe, p, m):
    """y[j] = sum_k p_k Fe[j - k m] on the lattice (Fe's last entry is the F = 0 sentinel; indices
    below 0 give 0)."""
    n = len(Fe) - 1
    y = np.zeros_like(Fe)
    for k, pk in enumerate(p):
        if pk == 0.0:
            continue
        s = k * m
        if s < n:
            y[s:n] += pk * Fe[:n - s]
    return y


def _shift_sum_adjoint(g, p, m):
    """Adjoint of _shift_sum: x[j] = sum_k p_k g[j + k m]."""
    n = len(g) - 1
    x = np.zeros_like(g)
    for k, pk in enumerate(p):
        if pk == 0.0:
            continue
        s = k * m
        if s < n:
            x[:n - s] += pk * g[s:n]
    return x


def neg_loglik(d, h, Fv, theta, pos):
    """Negative log-likelihood and its gradients with respect to lam (grid), F (lattice) and the
    log relative-risk factors theta of the positions in the stay (indicator arrays pos)."""
    G = d.G
    Fe = np.append(Fv, 0.0)
    kap = np.exp(np.tensordot(theta, pos, axes=1)) if len(theta) else 1.0
    hc = np.where(d.mask, h[d.g], 0.0) * kap
    fO = np.where(d.mask, Fe[d.jA] - Fe[d.jB], 0.0)
    Fd = _shift_sum(Fe, d.p, M)                           # sum_k p_k F(x - k) on the lattice
    FT = np.where(d.mask, Fd[d.jT] - Fd[d.jS], 0.0)          # window S <= O + K <= T
    num = np.maximum(np.sum(hc * fO, axis=1), 1e-300)
    den = np.maximum(np.sum(hc * FT, axis=1), 1e-300)
    nll = np.sum(d.cnt * (np.log(den) - np.log(num)))
    wn, wd = (d.cnt / num)[:, None], (d.cnt / den)[:, None]
    dhc = wd * FT - wn * fO                               # d nll / d (lam * kappa) per cell
    dh = np.bincount(d.g.ravel(), weights=(dhc * kap).ravel(), minlength=G)
    dth = np.tensordot(pos, dhc * hc, axes=([1, 2], [0, 1])) if len(theta) else np.zeros(0)
    qn, qd = (wn * hc).ravel(), (wd * hc).ravel()
    dF = (-np.bincount(d.jA.ravel(), weights=qn, minlength=G + 1)
          + np.bincount(d.jB.ravel(), weights=qn, minlength=G + 1))
    dF = dF + _shift_sum_adjoint(np.bincount(d.jT.ravel(), weights=qd, minlength=G + 1)
                                 - np.bincount(d.jS.ravel(), weights=qd, minlength=G + 1), d.p, M)
    dF = dF[:G]
    return nll, dh, dF, dth


def hat_basis(t, knots):
    B = np.zeros((len(t), len(knots)))
    i = np.clip(np.searchsorted(knots, t) - 1, 0, len(knots) - 2)
    u = (t - knots[i]) / (knots[i + 1] - knots[i])
    B[np.arange(len(t)), i] = 1.0 - u
    B[np.arange(len(t)), i + 1] = u
    return B


def fit_structure(d, last_dispatch, rows, init=None):
    """Penalised fit with relative-risk factors on the stay positions `rows` (indices into
    ReportList.pos_all). Returns (BIC, median, q95); the BIC uses the unpenalised log-likelihood and
    counts only the position factors (the curve and the density are common to all structures)."""
    pos = d.pos_all[list(rows)]
    npos = len(rows)
    top_t = float(min(last_dispatch, d.T) + 1)
    nk = max(3, int(round(top_t / KNOT_STEP)) + 1)
    B = hat_basis(np.minimum(d.x, top_t), np.linspace(0.0, top_t, nk))[:, 1:]   # log lam(0) = 0
    nb = B.shape[1]
    D2 = np.diff(np.eye(nb), 2, axis=0)

    def curve(beta):
        lh = B @ beta
        return np.exp(lh - lh.max())

    def pen_h(beta):
        r = D2 @ beta
        return PEN_H * r @ r, 2.0 * PEN_H * D2.T @ r

    def pen_k(theta):
        return PEN_K * theta @ theta, 2.0 * PEN_K * theta

    # stage 1: lognormal latency (starting values for the sieve)
    def obj_ln(p):
        mu, ls, beta, theta = p[0], p[1], p[2:2 + nb], p[2 + nb:]
        sig = np.exp(ls)
        h = curve(beta)
        z = (np.log(np.minimum(d.x, SUPPORT)) - mu) / sig
        top = special.ndtr((np.log(SUPPORT) - mu) / sig)
        Fv = special.ndtr(z) / top
        nll, dh, dF, dth = neg_loglik(d, h, Fv, theta, pos)
        phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
        zt = (np.log(SUPPORT) - mu) / sig
        phit = np.exp(-0.5 * zt * zt) / np.sqrt(2.0 * np.pi)
        cap = d.x < SUPPORT
        dF_mu = np.where(cap, (-phi / sig + Fv * phit / sig) / top, 0.0)
        dF_ls = np.where(cap, (-phi * z + Fv * phit * zt) / top, 0.0)
        ph, gph = pen_h(beta)
        pk, gpk = pen_k(theta)
        return nll + ph + pk, np.concatenate([[dF @ dF_mu, dF @ dF_ls], B.T @ (dh * h) + gph, dth + gpk])

    if init is None:
        p0 = np.concatenate([[np.log(5.0), np.log(0.5)], np.zeros(nb), np.zeros(npos)])
        r1 = optimize.minimize(obj_ln, p0, jac=True, method="L-BFGS-B", options={"maxiter": 5000})
        mu1, sig1, beta1, theta1 = r1.x[0], np.exp(r1.x[1]), r1.x[2:2 + nb], r1.x[2 + nb:]

    # stage 2: lognormal-mixture sieve for the latency density
    loc = np.linspace(SIEVE_LO, SIEVE_HI, SIEVE_K)
    s = loc[1] - loc[0]
    top = special.ndtr((np.log(SUPPORT) - loc) / s)

    def basis(t):
        t = np.minimum(np.atleast_1d(t), SUPPORT)          # each component truncated to (0, SUPPORT]
        return special.ndtr((np.log(t)[:, None] - loc[None, :]) / s) / top[None, :]

    Phi = basis(d.x)
    D3 = np.diff(np.eye(SIEVE_K), 3, axis=0)

    def weights(a):
        e = np.exp(a - a.max())
        return e / e.sum()

    def obj_sv(p):
        a, beta, theta = p[:SIEVE_K], p[SIEVE_K:SIEVE_K + nb], p[SIEVE_K + nb:]
        wts = weights(a)
        h = curve(beta)
        nll, dh, dF, dth = neg_loglik(d, h, Phi @ wts, theta, pos)
        gw = Phi.T @ dF
        r = D3 @ a
        ph, gph = pen_h(beta)
        pk, gpk = pen_k(theta)
        g_a = wts * (gw - wts @ gw) + 2.0 * PEN_F * D3.T @ r
        return nll + PEN_F * r @ r + ph + pk, np.concatenate([g_a, B.T @ (dh * h) + gph, dth + gpk])

    if init is None:
        sig_eff = np.sqrt(max(sig1 ** 2 - s ** 2, 0.25 * sig1 ** 2))
        x0 = np.concatenate([-0.5 * ((loc - mu1) / sig_eff) ** 2, beta1, theta1])
    else:                                                  # warm start from a smaller structure
        x0 = np.concatenate([init["a"], init["beta"], [init["theta"].get(r, 0.0) for r in rows]])
    r2 = optimize.minimize(obj_sv, x0, jac=True, method="L-BFGS-B", options={"maxiter": 20000})
    wts = weights(r2.x[:SIEVE_K])
    nll = neg_loglik(d, curve(r2.x[SIEVE_K:SIEVE_K + nb]), Phi @ wts, r2.x[SIEVE_K + nb:], pos)[0]

    def cdf(t):
        return float(basis(t)[0] @ wts)

    def quantile(q):
        return optimize.brentq(lambda t: cdf(t) - q, 1e-6, SUPPORT, xtol=1e-10)

    state = {"a": r2.x[:SIEVE_K], "beta": r2.x[SIEVE_K:SIEVE_K + nb],
             "theta": dict(zip(rows, r2.x[SIEVE_K + nb:])),
             "h": curve(r2.x[SIEVE_K:SIEVE_K + nb]), "F": Phi @ wts}
    return 2.0 * nll + npos * np.log(d.n), quantile(0.5), quantile(0.95), state


def fit(d, last_dispatch):
    """Lognormal-start fit without position factors, then the full fit with a free factor for each of the first
    SPAN and the last SPAN days of the stay, warm-started from it. Returns (median, q95)."""
    global selected
    r0 = fit_structure(d, last_dispatch, ())
    rf = fit_structure(d, last_dispatch, tuple(range(2 * SPAN)), init=r0[3])
    selected = tuple(range(2 * SPAN))
    return rf[1], rf[2]


def make_reports(raw, S, T, cell):
    return ReportList(raw[:, 1], raw[:, 2], raw[:, 3], T, delay_pmf(raw[:, 3], raw[:, 4], S, T), S, cell)


def load_data(data, prefix=""):
    """(ReportList, last dispatch day) of a data directory; prefix = "hidden_" for the verifier's stored copies."""
    data = Path(data)
    study = json.loads((data / f"{prefix}surveillance.json").read_text())
    S, T, TB = int(study["surveillance_start_day"]), int(study["export_day"]), int(study["last_dispatch_day"])
    raw = np.loadtxt(data / f"{prefix}reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    n = json.loads((data / f"{prefix}nursery.json").read_text())
    cell = min(M - 1, int(0.5 * (n["irrigation_start_hour"] + n["irrigation_end_hour"]) / 24.0 * M))
    return make_reports(raw, S, T, cell), TB


def irrigation_cell(data):
    """Lattice cell (of M per day) that holds the middle of the daily irrigation window: infection is possible
    only then, so the exposure of every stay day sits at that point of the day."""
    n = json.loads((data / "nursery.json").read_text())
    c = 0.5 * (n["irrigation_start_hour"] + n["irrigation_end_hour"]) / 24.0
    return min(M - 1, int(c * M))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    data = Path(a.data_dir)
    study = json.loads((data / "surveillance.json").read_text())
    S, T, TB = int(study["surveillance_start_day"]), int(study["export_day"]), int(study["last_dispatch_day"])
    raw = np.loadtxt(data / "reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    d = make_reports(raw, S, T, irrigation_cell(data))
    med, q95 = fit(d, TB)
    Path(a.output).write_text(json.dumps({"median": float(med), "q95": float(q95)}) + "\n")


if __name__ == "__main__":
    main()
