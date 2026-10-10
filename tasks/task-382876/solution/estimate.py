"""Reference estimator for incubation-period-truncated-linelist.

usage: python3 estimate.py --data-dir <DIR> --output <FILE>

Joint maximum (penalised) likelihood for a right-truncated, doubly interval-censored line list.

Model
  * infection times follow the epidemic curve h(t) on [0, T + 1); log h is piecewise linear
    with knots every KNOT_STEP days (second-difference penalty);
  * incubation periods have density f, modelled as a mixture of K lognormal components at fixed
    log-locations with free weights (third-difference penalty on the log-weights, so the
    unpenalised shape is lognormal-like and the tail is never extrapolated as a power law);
  * the exposure window is coarsened at random, so given the window the infection time has
    density proportional to h on the window (not uniform);
  * a case is listed only if its onset day is <= T, so each likelihood contribution is divided
    by P(onset day <= T) = int h(e) F(T + 1 - e) de / int h(e) de.

Likelihood of the n listed cases (days are [d, d + 1) intervals):
  prod_i  int_{L_i}^{R_i + 1} h(e) [F(O_i + 1 - e) - F(O_i - e)] de  /  (int_0^{T+1} h(e) F(T + 1 - e) de)^n
Integrals use the midpoint rule on a 1/M-day lattice; on that lattice every CDF argument falls on
the same grid x_j = (j + 0.5)/M, so F is evaluated once per likelihood call. Analytic gradients,
L-BFGS-B. The median and the 95th percentile are read from the fitted F.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import optimize, special

M = 4                       # lattice points per day
KNOT_STEP = 5.0             # days between knots of log h
PEN_H = 1.0                 # penalty on second differences of log h at the knots
SIEVE_K = 24                # lognormal components of the incubation density
SIEVE_LO, SIEVE_HI = np.log(0.5), np.log(24.0)
PEN_F = 3.0                 # penalty on third differences of the component log-weights
SUPPORT = 21.0              # stated maximum incubation period (days)


class LineList:
    def __init__(self, start, end, onset, T):
        start, end, onset = (np.asarray(a, np.int64) for a in (start, end, onset))
        self.n, self.T = len(onset), int(T)
        self.G = (self.T + 1) * M
        self.x = (np.arange(self.G) + 0.5) / M          # infection grid == CDF lattice
        width = (end + 1 - start) * M
        k = np.arange(int(width.max()))
        self.mask = k[None, :] < width[:, None]
        self.g = np.where(self.mask, start[:, None] * M + k[None, :], 0)
        jA = M * (onset[:, None] + 1) - 1 - self.g      # lattice index of O + 1 - e
        jB = jA - M                                      # lattice index of O - e (< 0: F = 0)
        self.jA = np.where(self.mask, jA, 0)
        self.jB = np.where(self.mask & (jB >= 0), jB, self.G)
        self.jT = M * (self.T + 1) - 1 - np.arange(self.G)   # lattice index of T + 1 - e


def neg_loglik(d, h, Fv):
    """Negative log-likelihood and its gradients with respect to h (grid) and F (lattice)."""
    G = d.G
    Fe = np.append(Fv, 0.0)
    fO = np.where(d.mask, Fe[d.jA] - Fe[d.jB], 0.0)
    hc = np.where(d.mask, h[d.g], 0.0)
    num = np.maximum(np.sum(hc * fO, axis=1), 1e-300)
    FT = Fv[d.jT]
    den = np.sum(h * FT)
    nll = -np.sum(np.log(num)) + d.n * np.log(den)
    w = 1.0 / num[:, None]
    dh = -np.bincount(d.g.ravel(), weights=(w * fO).ravel(), minlength=G) + d.n * FT / den
    wq = (w * hc).ravel()
    dF = (-np.bincount(d.jA.ravel(), weights=wq, minlength=G + 1)
          + np.bincount(d.jB.ravel(), weights=wq, minlength=G + 1))[:G]
    dF += np.bincount(d.jT, weights=d.n * h / den, minlength=G)
    return nll, dh, dF


def hat_basis(t, knots):
    B = np.zeros((len(t), len(knots)))
    i = np.clip(np.searchsorted(knots, t) - 1, 0, len(knots) - 2)
    u = (t - knots[i]) / (knots[i + 1] - knots[i])
    B[np.arange(len(t)), i] = 1.0 - u
    B[np.arange(len(t)), i + 1] = u
    return B


def lognormal_cdf(x, mu, sig):
    return special.ndtr((np.log(x) - mu) / sig)


def fit(d):
    nk = max(3, int(round((d.T + 1) / KNOT_STEP)) + 1)
    B = hat_basis(d.x, np.linspace(0.0, d.T + 1.0, nk))[:, 1:]   # log h(0) = 0 fixes the scale
    nb = B.shape[1]
    D2 = np.diff(np.eye(nb), 2, axis=0)

    def curve(beta):
        lh = B @ beta
        return np.exp(lh - lh.max())

    def pen_h(beta):
        r = D2 @ beta
        return PEN_H * r @ r, 2.0 * PEN_H * D2.T @ r

    # stage 1: lognormal incubation (starting values for the sieve)
    def obj_ln(p):
        mu, ls, beta = p[0], p[1], p[2:]
        sig = np.exp(ls)
        h = curve(beta)
        z = (np.log(d.x) - mu) / sig
        Fv = special.ndtr(z)
        nll, dh, dF = neg_loglik(d, h, Fv)
        phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
        g_mu = dF @ (-phi / sig)
        g_ls = dF @ (-phi * z)
        ph, gph = pen_h(beta)
        return nll + ph, np.concatenate([[g_mu, g_ls], B.T @ (dh * h) + gph])

    p0 = np.concatenate([[np.log(5.0), np.log(0.5)], np.zeros(nb)])
    r1 = optimize.minimize(obj_ln, p0, jac=True, method="L-BFGS-B", options={"maxiter": 5000})
    mu1, sig1, beta1 = r1.x[0], np.exp(r1.x[1]), r1.x[2:]

    # stage 2: lognormal-mixture sieve for the incubation density
    loc = np.linspace(SIEVE_LO, SIEVE_HI, SIEVE_K)
    s = loc[1] - loc[0]
    def basis(t):
        # each component is a lognormal truncated to (0, SUPPORT]
        t = np.minimum(np.atleast_1d(t), SUPPORT)
        top = special.ndtr((np.log(SUPPORT) - loc) / s)
        return special.ndtr((np.log(t)[:, None] - loc[None, :]) / s) / top[None, :]

    Phi = basis(d.x)
    D3 = np.diff(np.eye(SIEVE_K), 3, axis=0)

    def weights(a):
        e = np.exp(a - a.max())
        return e / e.sum()

    def obj_sv(p):
        a, beta = p[:SIEVE_K], p[SIEVE_K:]
        wts = weights(a)
        h = curve(beta)
        nll, dh, dF = neg_loglik(d, h, Phi @ wts)
        gw = Phi.T @ dF
        r = D3 @ a
        ph, gph = pen_h(beta)
        g_a = wts * (gw - wts @ gw) + 2.0 * PEN_F * D3.T @ r
        return nll + PEN_F * r @ r + ph, np.concatenate([g_a, B.T @ (dh * h) + gph])

    sig_eff = np.sqrt(max(sig1 ** 2 - s ** 2, 0.25 * sig1 ** 2))
    a0 = -0.5 * ((loc - mu1) / sig_eff) ** 2
    r2 = optimize.minimize(obj_sv, np.concatenate([a0, beta1]), jac=True, method="L-BFGS-B",
                           options={"maxiter": 20000})
    wts = weights(r2.x[:SIEVE_K])

    def cdf(t):
        return float(basis(t)[0] @ wts)

    def quantile(q):
        return optimize.brentq(lambda t: cdf(t) - q, 1e-6, SUPPORT, xtol=1e-10)

    return quantile(0.5), quantile(0.95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    data = Path(a.data_dir)
    T = int(json.loads((data / "study.json").read_text())["study_end_day"])
    raw = np.loadtxt(data / "cases.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    d = LineList(raw[:, 1], raw[:, 2], raw[:, 3], T)
    med, q95 = fit(d)
    Path(a.output).write_text(json.dumps({"median": float(med), "q95": float(q95)}) + "\n")


if __name__ == "__main__":
    main()
