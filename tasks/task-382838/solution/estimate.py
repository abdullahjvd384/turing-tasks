"""Reference estimator for spoilage-latency-truncated-reports (spoilage reports traced to a
contaminated cold store).

usage: python3 estimate.py --data-dir <DIR> --output <FILE>

Penalised maximum likelihood of the spoilage day given the stay, with the structure of the
within-stay relative risk chosen from the data.

Model
  * a reported lot was contaminated in the store during its stay [intake, dispatch + 1); the stay
    was chosen independently of the contamination, so given the stay the contamination time has
    density proportional to lam(t) * kappa(position of the day in the stay), where lam is the
    store's contamination intensity and kappa the relative risk of the stay day (NOT the
    contamination curve of the reported lots, which also reflects how many lots were in the store);
  * log lam is piecewise linear with knots every KNOT_STEP days (second-difference penalty);
  * kappa: free log relative-risk factors for selected stay positions (light ridge penalty).
    Candidate structures: none; intake day and dispatch day; the first two and the last two days.
    Each is fitted in full and the smallest BIC (unpenalised log-likelihood + log(n) per factor) is
    kept, i.e. the structure is diagnosed from the data, not assumed;
  * latent periods have density f, a mixture of SIEVE_K lognormal components at fixed
    log-locations, each truncated to the stated 21-day maximum, with free weights (third-difference
    penalty on the log-weights, so the unpenalised shape is lognormal-like);
  * a lot is reported only if its spoilage day is <= T, so each report's likelihood is conditioned
    on that event given its stay.

Likelihood of the reports (days are [d, d + 1) intervals; w = lam * kappa):
  prod_i  int_{a_i}^{b_i+1} w(e) [F(O_i + 1 - e) - F(O_i - e)] de  /  int_{a_i}^{b_i+1} w(e) F(T + 1 - e) de
The daily intake volumes, the dwell-time distribution and the recall selection cancel. Integrals
use the midpoint rule on a 1/M-day lattice; every CDF argument falls on the grid x_j = (j + 0.5)/M,
so F is evaluated once per call. Identical (intake, dispatch, spoilage) reports share one term.
Analytic gradients, L-BFGS-B, started from a lognormal fit; the candidate structures run in
parallel on Linux.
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
SPAN = 2                    # position indicators: the first SPAN and the last SPAN days of a stay
# Position structures compared by BIC (rows of ReportList.pos_all: intake day, 2nd day, dispatch day,
# day before dispatch): none, intake and dispatch days only, first two and last two days of the stay.
CANDIDATES = ((), (0, 2), (0, 1, 2, 3))
selected = None             # the structure BIC chose in the last fit (diagnostic only)


class ReportList:
    def __init__(self, intake, dispatch, spoilage, T):
        rows = np.stack([np.asarray(v, np.int64) for v in (intake, dispatch, spoilage)], axis=1)
        rows, cnt = np.unique(rows, axis=0, return_counts=True)   # identical reports share one term
        a, b0, o = rows[:, 0], rows[:, 1], rows[:, 2]
        self.cnt = cnt.astype(float)
        b = np.minimum(b0, T)                             # contamination after day T cannot be reported
        self.n, self.T = int(cnt.sum()), int(T)
        self.G = (self.T + 1) * M
        self.x = (np.arange(self.G) + 0.5) / M            # contamination grid == CDF lattice
        width = (b + 1 - a) * M
        k = np.arange(int(width.max()))
        self.mask = k[None, :] < width[:, None]
        self.g = np.where(self.mask, a[:, None] * M + k[None, :], 0)
        jA = M * (o[:, None] + 1) - 1 - self.g            # lattice index of O + 1 - e (< 0: F = 0)
        jB = jA - M                                        # lattice index of O - e
        jT = M * (self.T + 1) - 1 - self.g                # lattice index of T + 1 - e
        self.jA = np.where(self.mask & (jA >= 0), jA, self.G)
        self.jB = np.where(self.mask & (jB >= 0), jB, self.G)
        self.jT = np.where(self.mask & (jT >= 0), jT, self.G)
        day = self.g // M                                  # calendar day of each lattice cell
        since, until = day - a[:, None], b0[:, None] - day  # position counted from intake / dispatch
        # position indicators: day k after intake (rows 0..SPAN-1) and day k before dispatch
        # (rows SPAN..2*SPAN-1); k = 0 is the intake / dispatch day itself
        self.pos_all = np.stack([np.where(self.mask, since == k, False) for k in range(SPAN)]
                                + [np.where(self.mask, until == k, False) for k in range(SPAN)]
                                ).astype(float)


def neg_loglik(d, h, Fv, theta, pos):
    """Negative log-likelihood and its gradients with respect to lam (grid), F (lattice) and the
    log relative-risk factors theta of the positions in the stay (indicator arrays pos)."""
    G = d.G
    Fe = np.append(Fv, 0.0)
    kap = np.exp(np.tensordot(theta, pos, axes=1)) if len(theta) else 1.0
    hc = np.where(d.mask, h[d.g], 0.0) * kap
    fO = np.where(d.mask, Fe[d.jA] - Fe[d.jB], 0.0)
    FT = np.where(d.mask, Fe[d.jT], 0.0)
    num = np.maximum(np.sum(hc * fO, axis=1), 1e-300)
    den = np.maximum(np.sum(hc * FT, axis=1), 1e-300)
    nll = np.sum(d.cnt * (np.log(den) - np.log(num)))
    wn, wd = (d.cnt / num)[:, None], (d.cnt / den)[:, None]
    dhc = wd * FT - wn * fO                               # d nll / d (lam * kappa) per cell
    dh = np.bincount(d.g.ravel(), weights=(dhc * kap).ravel(), minlength=G)
    dth = np.tensordot(pos, dhc * hc, axes=([1, 2], [0, 1])) if len(theta) else np.zeros(0)
    qn, qd = (wn * hc).ravel(), (wd * hc).ravel()
    dF = (-np.bincount(d.jA.ravel(), weights=qn, minlength=G + 1)
          + np.bincount(d.jB.ravel(), weights=qn, minlength=G + 1)
          + np.bincount(d.jT.ravel(), weights=qd, minlength=G + 1))[:G]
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
    """Fit every candidate position structure (each warm-started from the previous, smaller one)
    and keep the one with the smallest BIC. Returns (median, q95)."""
    global selected
    results, state = [], None
    for rows in CANDIDATES:
        r = fit_structure(d, last_dispatch, rows, init=state)
        results.append(r)
        state = r[3]
    k = int(np.argmin([r[0] for r in results]))
    selected = CANDIDATES[k]
    return results[k][1], results[k][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    data = Path(a.data_dir)
    study = json.loads((data / "store.json").read_text())
    T, TB = int(study["data_cutoff_day"]), int(study["last_dispatch_day"])
    raw = np.loadtxt(data / "reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    d = ReportList(raw[:, 1], raw[:, 2], raw[:, 3], T)
    med, q95 = fit(d, TB)
    Path(a.output).write_text(json.dumps({"median": float(med), "q95": float(q95)}) + "\n")


if __name__ == "__main__":
    main()
