"""Reference estimator for latent-failure-two-sided-claims-window, version 3 (warranty claims traced to a service
network that used a faulty fluid batch; check-out inspection, two claim routes, two portals).

usage: python3 estimate.py --data-dir <DIR> --output <FILE>

Penalised maximum likelihood of the recorded failure day given the stay, with exposure at the network's daily
fluid-service time, a free relative-risk factor for each of the first six and last six days of the stay, the
check-out inspection (a failure on or before the check-out day is recorded as the check-out day) and the two claim
portals (network claims recorded from the dealer-portal launch S_N, owner claims from the owner-portal launch S_O,
both up to the export day T), handled through route-specific claim-delay distributions.

Model
  * given its stay [a, b + 1), a claimed vehicle's exposure time has density proportional to lam(t) * kappa(day),
    lam the network's exposure intensity, kappa the relative risk of the stay day (check-in factor x check-out
    factor, each free for 0..5 days and 1 from 6 days on: twelve log factors, light ridge penalty);
  * exposure is possible only during the daily two-hour fluid service, so every stay day d contributes one exposure
    point at e = d + c, c the middle of the service window as a fraction of the day;
  * log lam is piecewise linear with knots every KNOT_STEP days (second-difference penalty);
  * latent periods have density f, a mixture of SIEVE_K lognormal components at fixed log-locations, truncated to
    the stated 21-day maximum, free weights (third-difference penalty on the log-weights);
  * the true failure day is floor(e + X). If it is on or before b, the failure was found at the check-out inspection:
    the recorded failure day is b and the network filed the claim K_N days after b. Otherwise the owner filed it K_O
    days after the failure day, K_O's distribution depending on the lag L = failure - b (1..7, the same from 8 on);
  * a network claim is in the file only if S_N <= b + K_N <= T, an owner claim only if S_O <= O + K_O <= T.
    The delay distributions are nonparametric maximum-likelihood estimates from the claimed pairs of each route and
    lag group (two-sided truncation: K observed only within [launch - origin, T - origin]), fixed point
    p_k = n_k / sum_i 1{k in I_i} / P(I_i);
  * the selection makes each vehicle's likelihood conditional on being in the file given its stay. With
    W_N(b) = P_N(S_N - b <= K <= T - b) and W_O(O) = P_O,L(O)(S_O - O <= K <= T - O):
        P(network claim in file | e) = F(b + 1 - e) W_N(b)
        P(owner claim of failure day O in file | e) = [F(O + 1 - e) - F(O - e)] W_O(O),  O = b + 1 .. T
    and the normaliser sums both routes over every hypothetical failure day (each with its own route and lag).

Likelihood of the claimed vehicles (w = lam * kappa at the exposure points of the stay):
  prod_i  sum_d w(d) A_i(d)  /  sum_d w(d) [F(b + 1 - e_d) W_N(b) + sum_O (F(O + 1 - e_d) - F(O - e_d)) W_O(O)]
with A_i(d) = F(b + 1 - e_d) for a network claim and F(O_i + 1 - e_d) - F(O_i - e_d) for an owner claim (the own
delay probability does not involve f and drops out). Arrival volumes, the stay-length distribution, the recall
selection and the probability of exposure cancel. Every CDF argument is m + 1 - c for an integer m, so F is evaluated
once per call on that grid. Analytic gradients, L-BFGS-B, started from a lognormal fit without position factors.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import optimize, special

KNOT_STEP = 5.0             # days between knots of log lam
PEN_H = 1.0                 # penalty on second differences of log lam at the knots
SIEVE_K = 24                # lognormal components of the latency density
SIEVE_LO, SIEVE_HI = np.log(0.5), np.log(24.0)
PEN_F = 3.0                 # penalty on third differences of the component log-weights
SUPPORT = 21.0              # stated maximum latent period (days)
PEN_K = 0.5                 # ridge penalty on the log relative-risk factors
SPAN = 6                    # free relative-risk factors: the first SPAN and the last SPAN days of a stay
MAX_DELAY = 14              # claim delays are whole days in 0..MAX_DELAY
N_LAG = 8                   # owner delay groups: lag 1, ..., 7, 8 or more days from check-out to failure
MAX_STAY = 21


def delay_pmf(origin, claim, lo_day, T, iters=20000, tol=1e-13):
    """Claim-delay distribution p_0..p_MAX_DELAY from two-sided truncated pairs: K = claim - origin is observed only
    if lo_day - origin <= K <= T - origin. Nonparametric maximum likelihood (fixed point)."""
    origin = np.asarray(origin, np.int64)
    k_obs = np.asarray(claim, np.int64) - origin
    if len(k_obs) == 0:
        return np.full(MAX_DELAY + 1, 1.0 / (MAX_DELAY + 1))
    if k_obs.min() < 0 or k_obs.max() > MAX_DELAY:
        raise ValueError("claim delays must lie in 0..%d days" % MAX_DELAY)
    lo = np.clip(lo_day - origin, 0, MAX_DELAY)
    hi = np.clip(T - origin, 0, MAX_DELAY)
    ks = np.arange(MAX_DELAY + 1)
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


def window_prob(p, lo, hi):
    """P(lo <= K <= hi) under the pmf p (bounds clipped to 0..MAX_DELAY; empty window -> 0)."""
    c = np.concatenate([[0.0], np.cumsum(p)])
    lo = np.clip(lo, 0, MAX_DELAY + 1)
    hi = np.clip(hi, -1, MAX_DELAY)
    return np.where(hi >= lo, c[np.maximum(hi + 1, 0)] - c[lo], 0.0)


class Claims:
    """Claimed vehicles of one file with everything the likelihood needs precomputed."""

    def __init__(self, raw, SN, SO, T, TB, centre):
        a, b, o, cl = (raw[:, k].astype(np.int64) for k in range(1, 5))
        if np.any(o < b) or np.any(b < a):
            raise ValueError("unexpected rows: failure before check-out day or check-out before check-in")
        self.SN, self.SO, self.T, self.TB, self.c = int(SN), int(SO), int(T), int(TB), float(centre)
        self.n = len(a)
        net = o == b
        lag = o - b
        # route-specific delay distributions
        self.pN = delay_pmf(b[net], cl[net], self.SN, self.T)
        self.pO = []
        for g in range(N_LAG):
            sel = (~net) & (np.minimum(lag, N_LAG) == g + 1)
            self.pO.append(delay_pmf(o[sel], cl[sel], self.SO, self.T))
        self.MM = self.T + MAX_STAY + 2                         # CDF grid m = 0..MM-1 (x = m + 1 - c)
        # stays (unique (a, b)) and their exposure points j = 0..b-a days before check-out
        stays, sid, scnt = np.unique(np.stack([a, b], 1), axis=0, return_inverse=True, return_counts=True)
        sid = sid.ravel()
        self.sa, self.sb, self.scnt = stays[:, 0], stays[:, 1], scnt.astype(float)
        J = MAX_STAY
        j = np.arange(J)
        self.smask = j[None, :] <= (self.sb - self.sa)[:, None]
        self.sday = np.where(self.smask, self.sb[:, None] - j[None, :], 0)          # calendar day of point j
        since, until = self.sday - self.sa[:, None], j[None, :] + 0 * self.sday
        self.pos = np.stack([np.where(self.smask, since == k, False) for k in range(SPAN)]
                            + [np.where(self.smask, until == k, False) for k in range(SPAN)]).astype(float)
        # denominator operator: Dn[b, j] = sum_m A[b, j, m] F_m   (b = 0..TB, j = 0..J-1)
        nb = self.TB + 1
        A = np.zeros((nb, J, self.MM + 1))                     # last column: F_{-1} = 0 sentinel
        for bb in range(nb):
            wn = float(window_prob(self.pN, self.SN - bb, self.T - bb))
            for jj in range(J):
                A[bb, jj, jj] += wn
            for L in range(1, self.T - bb + 1):
                O = bb + L
                g = min(L, N_LAG) - 1
                wo = float(window_prob(self.pO[g], self.SO - O, self.T - O))
                if wo == 0.0:
                    continue
                for jj in range(J):
                    m = jj + L
                    if m < self.MM:
                        A[bb, jj, m] += wo
                        A[bb, jj, m - 1] -= wo
        self.A = A[:, :, :self.MM].reshape(nb * J, self.MM)
        self.J = J
        # numerator rows: unique (stay, recorded failure day)
        key = np.stack([sid, o], 1)
        rows, rcnt = np.unique(key, axis=0, return_counts=True)
        self.rs, self.ro, self.rcnt = rows[:, 0], rows[:, 1], rcnt.astype(float)
        rb = self.sb[self.rs]
        rnet = self.ro == rb
        L = self.ro - rb
        m_hi = np.where(rnet[:, None], j[None, :], j[None, :] + L[:, None])         # index of F(.) with + sign
        m_lo = np.where(rnet[:, None], -1, j[None, :] + L[:, None] - 1)            # index with - sign (-1: none)
        rmask = self.smask[self.rs]
        self.m_hi = np.where(rmask, np.minimum(m_hi, self.MM - 1), self.MM)         # MM = zero sentinel
        self.m_lo = np.where(rmask & (m_lo >= 0), np.minimum(m_lo, self.MM - 1), self.MM)
        self.rmask = rmask
        self.x = np.arange(self.MM) + 1.0 - self.c                                  # CDF arguments


def neg_loglik(d, logw_s, Fm):
    """Negative log-likelihood and its gradients w.r.t. log w at the stay points (n_stays x J) and F on the grid."""
    w = np.where(d.smask, np.exp(logw_s), 0.0)
    Dn = (d.A @ Fm).reshape(-1, d.J)                         # per check-out day b and point j
    Ds = Dn[d.sb]                                            # per stay
    den = np.maximum(np.sum(w * Ds, axis=1), 1e-300)
    Fz = np.append(Fm, 0.0)
    X = np.where(d.rmask, Fz[d.m_hi] - Fz[d.m_lo], 0.0)
    wr = w[d.rs]
    num = np.maximum(np.sum(wr * X, axis=1), 1e-300)
    nll = np.sum(d.scnt * np.log(den)) - np.sum(d.rcnt * np.log(num))
    gd = (d.scnt / den)[:, None]
    gn = (d.rcnt / num)[:, None]
    # gradient w.r.t. w (then log w)
    dw = gd * Ds
    np.add.at(dw, d.rs, -gn * X)
    dlogw = dw * w
    # gradient w.r.t. F
    GD = np.zeros((d.TB + 1, d.J))
    np.add.at(GD, d.sb, gd * w)
    dF = d.A.T @ GD.ravel()
    q = (gn * wr).ravel()
    dFz = -np.bincount(d.m_hi.ravel(), weights=q, minlength=d.MM + 1) \
        + np.bincount(d.m_lo.ravel(), weights=q, minlength=d.MM + 1)
    dF = dF + dFz[:d.MM]
    return nll, dlogw, dF


def hat_basis(t, knots):
    B = np.zeros((len(t), len(knots)))
    i = np.clip(np.searchsorted(knots, t) - 1, 0, len(knots) - 2)
    u = (t - knots[i]) / (knots[i + 1] - knots[i])
    B[np.arange(len(t)), i] = 1.0 - u
    B[np.arange(len(t)), i + 1] = u
    return B


class Model:
    def __init__(self, d, kappa=True):
        self.d = d
        top_t = float(d.TB + 1)
        nk = max(3, int(round(top_t / KNOT_STEP)) + 1)
        tday = np.arange(d.TB + 1) + d.c
        self.Bday = hat_basis(tday, np.linspace(0.0, top_t, nk))[:, 1:]          # log lam(0) = 0
        self.nb = self.Bday.shape[1]
        self.D2 = np.diff(np.eye(self.nb), 2, axis=0)
        self.npos = 2 * SPAN if kappa else 0
        loc = np.linspace(SIEVE_LO, SIEVE_HI, SIEVE_K)
        self.loc, self.s = loc, loc[1] - loc[0]
        self.top = special.ndtr((np.log(SUPPORT) - loc) / self.s)
        self.Phi = self.basis(d.x)
        self.D3 = np.diff(np.eye(SIEVE_K), 3, axis=0)

    def basis(self, t):
        t = np.minimum(np.atleast_1d(np.asarray(t, float)), SUPPORT)
        return special.ndtr((np.log(t)[:, None] - self.loc[None, :]) / self.s) / self.top[None, :]

    def logw(self, beta, theta):
        d = self.d
        lh = self.Bday @ beta
        lw = lh[d.sday]
        if self.npos:
            lw = lw + np.tensordot(theta, d.pos, axes=1)
        return lw

    def chain(self, dlogw):
        """Gradient of log w (stay points) -> (beta, theta)."""
        d = self.d
        gl = np.bincount(d.sday.ravel(), weights=(dlogw * d.smask).ravel(), minlength=d.TB + 1)
        gb = self.Bday.T @ gl
        gt = np.tensordot(d.pos, dlogw, axes=([1, 2], [0, 1])) if self.npos else np.zeros(0)
        return gb, gt

    def penalties(self, beta, theta):
        r = self.D2 @ beta
        val = PEN_H * r @ r + PEN_K * theta @ theta
        return val, 2.0 * PEN_H * self.D2.T @ r, 2.0 * PEN_K * theta

    def fit_lognormal(self):
        d, nb = self.d, self.nb

        def obj(p):
            mu, ls, beta, theta = p[0], p[1], p[2:2 + nb], p[2 + nb:]
            sig = np.exp(ls)
            x = np.minimum(d.x, SUPPORT)
            z = (np.log(x) - mu) / sig
            zt = (np.log(SUPPORT) - mu) / sig
            top = special.ndtr(zt)
            Fm = special.ndtr(z) / top
            nll, dlw, dF = neg_loglik(d, self.logw(beta, theta), Fm)
            phi = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
            phit = np.exp(-0.5 * zt * zt) / np.sqrt(2 * np.pi)
            cap = d.x < SUPPORT
            dmu = np.where(cap, (-phi / sig + Fm * phit / sig) / top, 0.0)
            dls = np.where(cap, (-phi * z + Fm * phit * zt) / top, 0.0)
            gb, gt = self.chain(dlw)
            pv, pb, pt = self.penalties(beta, theta)
            return nll + pv, np.concatenate([[dF @ dmu, dF @ dls], gb + pb, gt + pt])

        p0 = np.concatenate([[np.log(6.0), np.log(0.4)], np.zeros(nb), np.zeros(self.npos)])
        bounds = [(np.log(0.5), np.log(SUPPORT)), (np.log(0.05), np.log(3.0))] + [(-30.0, 30.0)] * (nb + self.npos)
        r = optimize.minimize(obj, p0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 5000})
        return r.x

    def sieve_obj(self, p, pin=None):
        d, nb = self.d, self.nb
        a, beta, theta = p[:SIEVE_K], p[SIEVE_K:SIEVE_K + nb], p[SIEVE_K + nb:]
        e = np.exp(a - a.max())
        wts = e / e.sum()
        nll, dlw, dF = neg_loglik(d, self.logw(beta, theta), self.Phi @ wts)
        gw = self.Phi.T @ dF
        r = self.D3 @ a
        pv, pb, pt = self.penalties(beta, theta)
        val = nll + PEN_F * r @ r + pv
        if pin is not None:                                   # (F(x_pin) - q)^2 pin for profile scans
            phi_pin, q, wpin = pin
            dv = phi_pin @ wts - q
            val += wpin * dv * dv
            gw = gw + 2.0 * wpin * dv * phi_pin
        ga = wts * (gw - wts @ gw) + 2.0 * PEN_F * self.D3.T @ r
        gb, gt = self.chain(dlw)
        return val, np.concatenate([ga, gb + pb, gt + pt]), nll

    def fit_sieve(self, x0, pin=None):
        bounds = [(-60.0, 60.0)] * SIEVE_K + [(-30.0, 30.0)] * self.nb + [(-6.0, 6.0)] * self.npos
        r = optimize.minimize(lambda p: self.sieve_obj(p, pin)[:2], np.clip(x0, -59.0, 59.0), jac=True,
                              method="L-BFGS-B", bounds=bounds, options={"maxiter": 20000})
        return r.x, r.fun, self.sieve_obj(r.x, pin)[2]

    def start(self, ln):
        mu, sig = ln[0], np.exp(ln[1])
        sig_eff = np.sqrt(max(sig ** 2 - self.s ** 2, 0.25 * sig ** 2))
        theta = ln[2 + self.nb:]
        if self.npos and len(theta) == 0:
            theta = np.zeros(self.npos)
        return np.concatenate([-0.5 * ((self.loc - mu) / sig_eff) ** 2, ln[2:2 + self.nb], theta[:self.npos]])

    def cdf(self, p, t):
        a = p[:SIEVE_K]
        e = np.exp(a - a.max())
        return float(self.basis(t)[0] @ (e / e.sum()))

    def quantile(self, p, q):
        return optimize.brentq(lambda t: self.cdf(p, t) - q, 1e-6, SUPPORT, xtol=1e-10)


def fit(d):
    """Lognormal start (no position factors), then the sieve fit with the twelve factors free. Returns
    (median, q95, model, parameters)."""
    m0 = Model(d, kappa=False)
    ln = m0.fit_lognormal()
    m = Model(d, kappa=True)
    x0 = m.start(np.concatenate([ln, np.zeros(m.npos)]))
    p, _, _ = m.fit_sieve(x0)
    return m.quantile(p, 0.5), m.quantile(p, 0.95), m, p


def service_centre(data, prefix=""):
    n = json.loads((Path(data) / f"{prefix}network.json").read_text())
    return 0.5 * (n["service_start_hour"] + n["service_end_hour"]) / 24.0


def load_data(data, prefix=""):
    data = Path(data)
    st = json.loads((data / f"{prefix}portal.json").read_text())
    raw = np.loadtxt(data / f"{prefix}claims.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    return Claims(raw, st["network_portal_start_day"], st["owner_portal_start_day"], st["export_day"],
                  st["last_checkout_day"], service_centre(data, prefix))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    med, q95, _, _ = fit(load_data(a.data_dir))
    Path(a.output).write_text(json.dumps({"median": float(med), "q95": float(q95)}) + "\n")


if __name__ == "__main__":
    main()
