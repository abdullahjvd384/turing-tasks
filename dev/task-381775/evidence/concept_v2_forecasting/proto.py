"""Concept prototype for #381775 v2: hidden-structure probabilistic forecasting of weekly counts.

Generator (per dataset): U units, weeks t = 0..T-1
  mean    mu[u,t] = E[u,t] * exp(a[u] + s1 sin(2 pi t/52) + c1 cos(2 pi t/52)) * exp(z[t])
  shock   z[t] = rho z[t-1] + eta[t],  eta ~ N(0, tau^2 (1 - rho^2))        (common to all units)
  regime  r[u,t] in {calm, turbulent}: 2-state Markov chain per unit (persistent)
  count   y[u,t] ~ NegBin(mean mu[u,t], size k[r[u,t]])                        (regime changes the
          dispersion only, never the mean)

Forecast task: one-step-ahead predictive pmf for every unit and every sealed week, using only the past.
Ceiling: Bayes predictive of the TRUE model = Rao-Blackwellised particle filter (particles over z, exact
per-unit regime forward filter inside each particle).

Arms (all fitted on the development weeks, then run causally through the sealed weeks):
  nb_unit     per-unit NB with the true mean structure fitted by ML (log-linear in season), constant
              dispersion, no shock       <- the natural default
  nb_shock    NB with constant dispersion + common AR(1) shock (particle filter, regimes ignored)
  regime_only regimes (HMM per unit) but no shock
  full        full structure with ML-estimated parameters (here: true parameters as an upper bound proxy)
Score: mean over sealed (u, t) of log p_arm(y) - log p_ceiling(y)   [nats per count; 0 = ceiling]
"""
import json
import sys
import time

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import gammaln

KMAX = 600


def simulate(rng, U=40, T=416, rho=0.85, tau=0.18, k_calm=60.0, k_turb=2.5, p_cc=0.97, p_tt=0.90,
             base=20.0, s1=0.25, c1=0.10):
    a = np.log(base) + rng.normal(0, 0.5, U)
    E = np.exp(rng.normal(0, 0.2, U))[:, None] * (1 + 0.002 * np.arange(T))[None, :]
    t = np.arange(T)
    season = s1 * np.sin(2 * np.pi * t / 52) + c1 * np.cos(2 * np.pi * t / 52)
    z = np.zeros(T)
    z[0] = rng.normal(0, tau)
    for i in range(1, T):
        z[i] = rho * z[i - 1] + rng.normal(0, tau * np.sqrt(1 - rho * rho))
    r = np.zeros((U, T), int)
    pi_t = (1 - p_cc) / (2 - p_cc - p_tt)
    r[:, 0] = rng.uniform(size=U) < pi_t
    for i in range(1, T):
        stay = np.where(r[:, i - 1] == 1, p_tt, p_cc)
        flip = rng.uniform(size=U) >= stay
        r[:, i] = np.where(flip, 1 - r[:, i - 1], r[:, i - 1])
    mu = E * np.exp(a[:, None] + season[None, :] + z[None, :])
    k = np.where(r == 1, k_turb, k_calm)
    lam = rng.gamma(k, mu / k)
    y = rng.poisson(lam)
    par = dict(rho=rho, tau=tau, k=(k_calm, k_turb), P=((p_cc, 1 - p_cc), (1 - p_tt, p_tt)), a=a, s1=s1, c1=c1)
    return dict(y=y, E=E, mu_nozshock=E * np.exp(a[:, None] + season[None, :]), z=z, r=r, par=par)


def nb_logpmf(y, mu, k):
    return gammaln(y + k) - gammaln(k) - gammaln(y + 1) + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu))


@njit(cache=False)
def _nb_lp(y, mu, k):
    return (np.math.lgamma(y + k) - np.math.lgamma(k) - np.math.lgamma(y + 1.0)
            + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu)))


@njit(cache=False)
def rbpf(y, m0, rho, tau, ks, P, pi0, M, seed, use_shock, use_regime):
    """Causal one-step predictive log-density of y[u,t] given y[:, :t] under the structured model.
    m0[u,t]: mean without shock. Returns lp[u,t]."""
    np.random.seed(seed)
    U, T = y.shape
    lp = np.zeros((U, T))
    z = np.zeros(M)
    for m in range(M):
        z[m] = np.random.normal() * tau if use_shock else 0.0
    w = np.full(M, 1.0 / M)
    # regime probabilities per particle per unit (prob of turbulent), predictive before observing t
    q = np.full((M, U), pi0 if use_regime else 0.0)
    sig = tau * np.sqrt(1 - rho * rho)
    for t in range(T):
        if t > 0 and use_shock:
            for m in range(M):
                z[m] = rho * z[m] + sig * np.random.normal()
        # predictive density for each unit: mixture over particles and regimes
        for u in range(U):
            acc = 0.0
            for m in range(M):
                mu = m0[u, t] * np.exp(z[m])
                l0 = np.exp(_nb_lp(y[u, t], mu, ks[0]))
                l1 = np.exp(_nb_lp(y[u, t], mu, ks[1])) if use_regime else 0.0
                acc += w[m] * ((1 - q[m, u]) * l0 + q[m, u] * l1)
            lp[u, t] = np.log(acc + 1e-300)
        # update weights and regime filters with all units' observations
        logw = np.log(w + 1e-300)
        for m in range(M):
            mu_row = m0[:, t] * np.exp(z[m])
            for u in range(U):
                l0 = np.exp(_nb_lp(y[u, t], mu_row[u], ks[0]))
                l1 = np.exp(_nb_lp(y[u, t], mu_row[u], ks[1])) if use_regime else 0.0
                tot = (1 - q[m, u]) * l0 + q[m, u] * l1
                logw[m] += np.log(tot + 1e-300)
                if use_regime:
                    post1 = q[m, u] * l1 / (tot + 1e-300)
                    q[m, u] = post1 * P[1, 1] + (1 - post1) * P[0, 1]
        mx = logw.max()
        w = np.exp(logw - mx)
        w /= w.sum()
        ess = 1.0 / (w * w).sum()
        if ess < 0.5 * M and use_shock:                 # systematic resampling
            cs = np.cumsum(w)
            u0 = np.random.uniform() / M
            idx = np.empty(M, np.int64)
            j = 0
            for i in range(M):
                pos = u0 + i / M
                while cs[j] < pos and j < M - 1:
                    j += 1
                idx[i] = j
            z = z[idx].copy()
            q = q[idx].copy()
            w = np.full(M, 1.0 / M)
    return lp


def fit_nb_unit(y, E, T_dev):
    """Per-unit NB GLM: log mu = log E + a_u + s1 sin + c1 cos (shared season), constant dispersion k_u."""
    U = y.shape[0]
    t = np.arange(y.shape[1])
    X = np.column_stack([np.sin(2 * np.pi * t / 52), np.cos(2 * np.pi * t / 52)])
    m0 = np.zeros_like(E)
    ks = np.zeros(U)
    for u in range(U):
        def nll(th):
            a, s, c, lk = th
            mu = E[u, :T_dev] * np.exp(a + s * X[:T_dev, 0] + c * X[:T_dev, 1])
            return -nb_logpmf(y[u, :T_dev], mu, np.exp(lk)).sum()
        r = minimize(nll, [np.log(y[u, :T_dev].mean() / E[u, :T_dev].mean() + 1e-9), 0, 0, np.log(10)], method="L-BFGS-B")
        a, s, c, lk = r.x
        m0[u] = E[u] * np.exp(a + s * X[:, 0] + c * X[:, 1])
        ks[u] = np.exp(lk)
    return m0, ks


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    over = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    T_dev, T = 312, 416
    rng = np.random.default_rng(seed)
    sim = simulate(rng, T=T, **over)
    y, E, par = sim["y"], sim["E"], sim["par"]
    P = np.array(par["P"]); ks_true = np.array(par["k"])
    pi0 = (1 - P[0, 0]) / (2 - P[0, 0] - P[1, 1])
    t0 = time.time()
    lp_ceiling = rbpf(y, sim["mu_nozshock"], par["rho"], par["tau"], ks_true, P, pi0, 3000, seed, True, True)
    tc = time.time() - t0
    # arm: per-unit NB, constant dispersion, no shock (fit on dev, run through sealed)
    m0, kk = fit_nb_unit(y, E, T_dev)
    lp_nb = nb_logpmf(y, m0, kk[:, None])
    # arms with the true structural parameters (upper-bound proxies for structure-aware models)
    lp_shock = rbpf(y, sim["mu_nozshock"], par["rho"], par["tau"], np.array([np.mean(kk), np.mean(kk)]), P, 0.0, 3000, seed + 1, True, False)
    lp_reg = rbpf(y, sim["mu_nozshock"] * np.exp(0.0), par["rho"], 0.0, ks_true, P, pi0, 1, seed + 2, False, True)
    sl = slice(T_dev, T)
    out = {"seed": seed, "events_mean": float(y.mean()), "turb_frac": float(sim["r"].mean()), "ceiling_sec": round(tc),
           "gap_nb_unit": round(float((lp_nb[:, sl] - lp_ceiling[:, sl]).mean()), 4),
           "gap_shock_only_trueparams": round(float((lp_shock[:, sl] - lp_ceiling[:, sl]).mean()), 4),
           "gap_regime_only_trueparams": round(float((lp_reg[:, sl] - lp_ceiling[:, sl]).mean()), 4),
           "per_unit_gap_nb_min_max": [round(float(v), 3) for v in np.percentile((lp_nb[:, sl] - lp_ceiling[:, sl]).mean(1), [0, 100])]}
    print(json.dumps(out), flush=True)
