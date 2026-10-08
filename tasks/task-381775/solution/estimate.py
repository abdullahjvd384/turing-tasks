"""Reference estimator: joint longitudinal-survival model with delayed entry.

Model (t = years since diagnosis):
  m_i(t) = b0 + b1 t + b2 Z_i + u0_i + u1_i t,   (u0, u1) ~ N(0, D)
  y_ij   = m_i(t_ij) + eps,  eps ~ N(0, s^2)
  h_i(t) = lam k t^(k-1) exp(gam Z_i + alpha m_i(t))
  patient i is observed only if T_i > e_i (entry time)

Each patient contributes the likelihood of everything observed, conditional on being enrolled:

  L_i = int p(y_i | u) f(T_i, d_i | u) phi(u; 0, D) du  /  int S(e_i | u) phi(u; 0, D) du

The selection at entry acts on the random effects, so the denominator is the *marginal*
probability of surviving to entry (not S(e_i | u) inside the integral).

Numerics:
  * p(y_i | u) phi(u; 0, D) = p(y_i) N(u; mu_i, Sigma_i) in closed form (2 x 2 algebra), so the
    numerator is p(y_i) E[f(T_i, d_i | u)] under each patient's Gaussian posterior: adaptive
    Gauss-Hermite on that posterior;
  * the denominator is Gauss-Hermite on the prior;
  * H(t | u) = lam exp(gam Z + alpha a) int_0^t k s^(k-1) exp(alpha c s) ds, by Gauss-Legendre after
    the substitution s = t x^(2/k), which makes the integrand smooth for every k;
  * maximum likelihood by L-BFGS-B, started from a two-stage fit.

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.special import roots_hermite, roots_legendre

GH_POST = 9          # adaptive Gauss-Hermite points per dimension (patient posterior)
GH_PRIOR = 12        # Gauss-Hermite points per dimension (prior, entry probability)
GL_N = 24            # Gauss-Legendre points for the cumulative hazard


def load(data_dir):
    pat = pd.read_csv(f"{data_dir}/patients.csv").sort_values("id").reset_index(drop=True)
    mea = pd.read_csv(f"{data_dir}/measurements.csv")
    pos = pd.Series(np.arange(len(pat)), index=pat["id"].to_numpy())
    i = pos.loc[mea["id"].to_numpy()].to_numpy()
    t = mea["time"].to_numpy(float)
    y = mea["value"].to_numpy(float)
    N = len(pat)

    def s(x):
        return np.bincount(i, weights=x, minlength=N)
    stats = dict(n=s(np.ones_like(t)), St=s(t), Stt=s(t * t), Sy=s(y), Sty=s(t * y), Syy=s(y * y))
    return dict(Z=pat["treatment"].to_numpy(float), e=pat["entry"].to_numpy(float),
                T=pat["time"].to_numpy(float), d=pat["event"].to_numpy(float), stats=stats, N=N)


def unpack(th):
    b0, b1, b2, l0, l1, rz, ls, ll, lk, gam, alpha = th
    r = np.tanh(rz)
    L = np.array([[np.exp(l0), 0.0], [r * np.exp(l1), np.sqrt(1.0 - r * r) * np.exp(l1)]])
    return b0, b1, b2, L @ L.T, L, np.exp(ls), np.exp(ll), np.exp(lk), gam, alpha


def longitudinal(D, s, b0, b1, b2, data):
    """Per patient: log p(y_i), posterior mean mu_i and covariance Sigma_i of the random effects."""
    st, Z = data["stats"], data["Z"]
    n, St, Stt = st["n"], st["St"], st["Stt"]
    f0 = b0 + b2 * Z                                      # fixed intercept per patient
    zr0 = st["Sy"] - f0 * n - b1 * St                     # Z'r
    zr1 = st["Sty"] - f0 * St - b1 * Stt
    rr = st["Syy"] - 2 * (f0 * st["Sy"] + b1 * st["Sty"]) + f0 ** 2 * n + 2 * f0 * b1 * St + b1 ** 2 * Stt
    s2 = s * s
    Di = np.linalg.inv(D)
    P00 = Di[0, 0] + n / s2                                # posterior precision D^-1 + Z'Z / s^2
    P01 = Di[0, 1] + St / s2
    P11 = Di[1, 1] + Stt / s2
    det = P00 * P11 - P01 ** 2
    S00, S01, S11 = P11 / det, -P01 / det, P00 / det       # Sigma_i
    m0 = (S00 * zr0 + S01 * zr1) / s2
    m1 = (S01 * zr0 + S11 * zr1) / s2
    logdetD = np.log(np.linalg.det(D))
    quad = rr / s2 - (zr0 * m0 + zr1 * m1) / s2
    logp = -0.5 * (n * np.log(2 * np.pi * s2) + logdetD + np.log(det) + quad)
    c0 = np.sqrt(S00)                                      # Cholesky of Sigma_i
    c1 = S01 / c0
    c2 = np.sqrt(np.maximum(S11 - c1 ** 2, 1e-300))
    return logp, m0, m1, c0, c1, c2


@njit(cache=False)
def _cumhaz_int(t, beta, k, glx_k, glw2):
    """int_0^t k s^(k-1) exp(beta s) ds. With s = t x^(2/k) the integrand becomes
    2 t^k x exp(beta t x^(2/k)), smooth on [0, 1] for every k > 0, so Gauss-Legendre is accurate
    (relative error < 1e-7 for k in [0.8, 1.6]). glx_k = x^(2/k), glw2 = 2 x w."""
    acc = 0.0
    for g in range(glx_k.shape[0]):
        acc += glw2[g] * np.exp(beta * t * glx_k[g])
    return t ** k * acc


@njit(cache=False)
def _survival_part(lam, k, gam, alpha, b0, b1, b2, Z, e, T, d, logp, m0, m1, c0, c1, c2,
                   Lp00, Lp10, Lp11, hx, hw, px, pw, glx_k, glw2):
    N = T.shape[0]
    total = 0.0
    lk = np.log(lam) + np.log(k)
    for i in range(N):
        base = gam * Z[i]
        f0 = b0 + b2 * Z[i]
        # numerator: E[f(T, d | u)] under the patient's Gaussian posterior
        mx = -1e300
        vals = np.empty(hx.shape[0] * hx.shape[0])
        q = 0
        for j1 in range(hx.shape[0]):
            for j2 in range(hx.shape[0]):
                z1 = hx[j1]
                z2 = hx[j2]
                u0 = m0[i] + c0[i] * z1
                u1 = m1[i] + c1[i] * z1 + c2[i] * z2
                a = f0 + u0
                c = b1 + u1
                H = lam * np.exp(base + alpha * a) * _cumhaz_int(T[i], alpha * c, k, glx_k, glw2)
                v = -H + np.log(hw[j1] * hw[j2])
                if d[i] > 0:
                    v += lk + (k - 1.0) * np.log(T[i]) + base + alpha * (a + c * T[i])
                vals[q] = v
                if v > mx:
                    mx = v
                q += 1
        acc = 0.0
        for q2 in range(q):
            acc += np.exp(vals[q2] - mx)
        lnum = mx + np.log(acc)
        # denominator: marginal probability of surviving to entry, under the prior
        lden = 0.0
        if e[i] > 0.0:
            mx = -1e300
            vals2 = np.empty(px.shape[0] * px.shape[0])
            q = 0
            for j1 in range(px.shape[0]):
                for j2 in range(px.shape[0]):
                    u0 = Lp00 * px[j1]
                    u1 = Lp10 * px[j1] + Lp11 * px[j2]
                    a = f0 + u0
                    c = b1 + u1
                    v = -lam * np.exp(base + alpha * a) * _cumhaz_int(e[i], alpha * c, k, glx_k, glw2) \
                        + np.log(pw[j1] * pw[j2])
                    vals2[q] = v
                    if v > mx:
                        mx = v
                    q += 1
            acc = 0.0
            for q2 in range(q):
                acc += np.exp(vals2[q2] - mx)
            lden = mx + np.log(acc)
        total += logp[i] + lnum - lden
    return total


def make_nll(data):
    hx, hw = roots_hermite(GH_POST)
    px, pw = roots_hermite(GH_PRIOR)
    hx, hw = np.sqrt(2) * hx, hw / np.sqrt(np.pi)          # E over N(0, 1) per dimension
    px, pw = np.sqrt(2) * px, pw / np.sqrt(np.pi)
    glx, glw = roots_legendre(GL_N)
    glx, glw = 0.5 * (glx + 1.0), 0.5 * glw                # on [0, 1]

    def nll(th):
        b0, b1, b2, D, L, s, lam, k, gam, alpha = unpack(th)
        logp, m0, m1, c0, c1, c2 = longitudinal(D, s, b0, b1, b2, data)
        val = _survival_part(lam, k, gam, alpha, b0, b1, b2, data["Z"], data["e"], data["T"], data["d"],
                             logp, m0, m1, c0, c1, c2, L[0, 0], L[1, 0], L[1, 1],
                             hx, hw, px, pw, glx ** (2.0 / k), 2.0 * glx * glw)
        return -val if np.isfinite(val) else 1e300
    return nll


def two_stage_start(data):
    """Longitudinal ML alone (closed form per patient), then a Weibull fit with the posterior-mean
    trajectory plugged in (risk from entry). Only used as a starting point."""
    def nll_long(th):
        b0, b1, b2, l0, l1, rz, ls = th
        _, _, _, D, _, s, *_ = unpack(np.r_[th, 0.0, 0.0, 0.0, 0.0])
        return -longitudinal(D, s, b0, b1, b2, data)[0].sum()
    r = minimize(nll_long, [0.0, 0.0, 0.0, 0.0, np.log(0.3), 0.0, 0.0], method="L-BFGS-B",
                 bounds=[(-50, 50), (-10, 10), (-50, 50), (-6, 4), (-6, 3), (-3, 3), (-6, 4)])
    b0, b1, b2, D, L, s, *_ = unpack(np.r_[r.x, 0.0, 0.0, 0.0, 0.0])
    _, m0, m1, *_ = longitudinal(D, s, b0, b1, b2, data)
    a = b0 + b2 * data["Z"] + m0
    c = b1 + m1
    glx, glw = roots_legendre(GL_N)
    T, e, d, Z = data["T"], data["e"], data["d"], data["Z"]

    def nll_surv(p):
        ll, lk, gam, alpha = p
        lam, k = np.exp(ll), np.exp(lk)
        def H(t):
            tt = 0.5 * t[:, None] * (glx[None, :] + 1.0)
            return 0.5 * t * (lam * k * tt ** (k - 1) * np.exp(gam * Z[:, None] + alpha * (a[:, None] + c[:, None] * tt))
                              * glw[None, :]).sum(1)
        logh = ll + lk + (k - 1) * np.log(T) + gam * Z + alpha * (a + c * T)
        return -(d * logh - H(T) + H(e)).sum()
    q = minimize(nll_surv, [np.log(0.05) - 0.5 * b0, 0.0, 0.0, 0.5], method="L-BFGS-B",
                 bounds=[(-20, 5), (-2, 2), (-5, 5), (-5, 5)])
    return np.r_[r.x, q.x]


BOUNDS = [(-50, 50), (-10, 10), (-50, 50), (-6, 4), (-6, 3), (-3, 3), (-6, 4), (-25, 5), (-2, 2), (-5, 5), (-5, 5)]


def fit(data, th0):
    """Maximise the likelihood. The objective is the mean negative log-likelihood per patient: same
    optimum, but gradients of order one, so L-BFGS-B's first trial step stays in a sensible region
    (with the summed objective the first step can jump to where the likelihood underflows)."""
    nll = make_nll(data)
    lo, hi = np.array([b[0] for b in BOUNDS]), np.array([b[1] for b in BOUNDS])
    obj = lambda th: nll(th) / data["N"]
    best = None
    x0 = np.clip(th0, lo, hi)
    for attempt in range(3):
        r = minimize(obj, x0, method="L-BFGS-B", bounds=BOUNDS,
                     options={"maxiter": 2000, "maxfun": 50000, "ftol": 1e-12, "gtol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
        if np.max(np.abs(r.x - x0)) > 1e-4 and np.isfinite(r.fun):
            break
        x0 = np.clip(th0 + 0.05 * (attempt + 1) * np.sign(np.random.default_rng(attempt).normal(size=len(th0))), lo, hi)
    return best.x


def estimate(data_dir):
    data = load(data_dir)
    th = fit(data, two_stage_start(data))
    return {"alpha": round(float(th[10]), 6), "slope": round(float(th[1]), 6), "treatment": round(float(th[9]), 6)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.output, "w") as fh:
        json.dump(estimate(args.data_dir), fh, indent=1)
