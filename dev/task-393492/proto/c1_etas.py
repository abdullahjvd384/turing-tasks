"""Kill-fast probe for candidate C1: temporal ETAS with short-term aftershock incompleteness (coda masking).

Complete process: events m >= m0 (GR, b), ETAS intensity mu + sum K 10^{alpha (m_j-m0)} f(t-t_j),
f Omori density (p-1) c^{p-1} (t+c)^{-p}.  Masking: an event (t, m) is recorded iff
m > max_j [m_j - A - G log10(t - t_j)]  over all earlier events j (recorded or not), t in days.
Target: branching ratio n = K b / (b - alpha).
Attacks: (1) naive ETAS MLE on recorded events; (2) ETAS with the masking envelope computed from the
recorded events only, thinned likelihood (Omi/Mizrahi style), triggers = recorded events.
"""
import numpy as np, sys, time
from numba import njit
from scipy.optimize import minimize

LN10 = np.log(10.0)

def simulate(mu, K, alpha, b, c, p, T, m0, rng, mmax=8.0):
    beta = b * LN10
    def mags(k):
        u = rng.random(k)
        # truncated GR at mmax
        return m0 - np.log(1 - u * (1 - np.exp(-beta * (mmax - m0)))) / beta
    nb = rng.poisson(mu * T)
    t = list(rng.uniform(0, T, nb)); m = list(mags(nb))
    gen = list(zip(t, m))
    while gen:
        new = []
        for (tj, mj) in gen:
            k = rng.poisson(K * 10 ** (alpha * (mj - m0)))
            if k == 0:
                continue
            u = rng.random(k)
            dt = c * ((1 - u) ** (-1.0 / (p - 1)) - 1)
            tt = tj + dt
            mm = mags(k)
            for a_, b_ in zip(tt, mm):
                if a_ < T:
                    new.append((a_, b_))
        t += [x[0] for x in new]; m += [x[1] for x in new]
        gen = new
    o = np.argsort(t)
    return np.array(t)[o], np.array(m)[o]

@njit(cache=False)
def mask(t, m, A, G, horizon):
    n = t.size
    rec = np.ones(n, dtype=np.bool_)
    for i in range(n):
        j = i - 1
        while j >= 0 and t[i] - t[j] < horizon:
            dt = t[i] - t[j]
            if dt <= 0:
                env = 99.0
            else:
                env = m[j] - A - G * np.log10(dt)
            if m[i] <= env:
                rec[i] = False
                break
            j -= 1
    return rec

@njit(cache=False)
def env_recorded(t, m, A, G, horizon, tq):
    # masking threshold at query times tq computed from recorded events only
    out = np.full(tq.size, -99.0)
    j0 = 0
    for q in range(tq.size):
        while j0 < t.size and t[j0] < tq[q] - horizon:
            j0 += 1
        best = -99.0
        j = j0
        while j < t.size and t[j] < tq[q]:
            dt = tq[q] - t[j]
            e = m[j] - A - G * np.log10(dt)
            if e > best:
                best = e
            j += 1
        out[q] = best
    return out

@njit(cache=False)
def negll(theta, t, m, m0, T, mc_i, w_lo, w_hi, w_frac):
    # theta: log mu, log K, alpha, log c, log(p-1); magnitudes above threshold mc (>= m0)
    mu = np.exp(theta[0]); K = np.exp(theta[1]); al = theta[2]
    c = np.exp(theta[3]); p = 1.0 + np.exp(theta[4])
    n = t.size
    ll = 0.0
    for i in range(n):
        lam = mu
        for j in range(i):
            dt = t[i] - t[j]
            lam += K * 10 ** (al * (m[j] - m0)) * (p - 1) * c ** (p - 1) * (dt + c) ** (-p)
        ll += np.log(lam * w_frac_at(mc_i[i]))
    # compensator: integral of lam(t) * P(m > mc(t)) dt via piecewise-constant thinning on a grid
    comp = 0.0
    for g in range(w_lo.size):
        a = w_lo[g]; bnd = w_hi[g]; fr = w_frac[g]
        I = mu * (bnd - a)
        for j in range(n):
            if t[j] >= bnd:
                break
            lo = max(a - t[j], 0.0); hi = bnd - t[j]
            if hi <= 0:
                continue
            F = (1 + lo / c) ** (1 - p) - (1 + hi / c) ** (1 - p)
            I += K * 10 ** (al * (m[j] - m0)) * F
        comp += I * fr
    return -(ll - comp)

@njit(cache=False)
def w_frac_at(x):
    return 1.0

def fit(t, m, m0, T, thin=None, x0=None):
    # thin: (grid_lo, grid_hi, fraction recorded per grid cell), mc per event ignored for log term
    if thin is None:
        lo = np.array([0.0]); hi = np.array([T]); fr = np.array([1.0])
    else:
        lo, hi, fr = thin
    mc_i = np.zeros(t.size)
    x0 = np.array([np.log(0.5), np.log(0.1), 0.8, np.log(0.01), np.log(0.1)]) if x0 is None else x0
    f = lambda th: negll(th, t, m, m0, T, mc_i, lo, hi, fr)
    r = minimize(f, x0, method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-4, fatol=1e-4))
    r = minimize(f, r.x, method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-5, fatol=1e-5))
    th = r.x
    return dict(mu=np.exp(th[0]), K=np.exp(th[1]), alpha=th[2], c=np.exp(th[3]), p=1 + np.exp(th[4])), th

def bvalue(m, mc):
    x = m[m >= mc] - mc
    return 1.0 / (LN10 * x.mean())

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    rng = np.random.default_rng(seed)
    m0 = 2.0
    mu, K, alpha, b, c, p, T = 0.25, 0.08, 0.85, 1.0, 0.002, 1.15, 3000.0
    A, G = 4.5, 0.75
    t0 = time.time()
    t, m = simulate(mu, K, alpha, b, c, p, T, m0, rng)
    rec = mask(t, m, A, G, 5.0)
    n_true = K * b / (b - alpha)
    print(f"seed {seed}: complete {t.size}, recorded {rec.sum()} ({1-rec.mean():.1%} masked), "
          f"max m {m.max():.2f}, n_true {n_true:.3f}, sim {time.time()-t0:.1f}s", flush=True)
    tr, mr = t[rec], m[rec]
    # complete-data fit (information wall)
    t0 = time.time()
    pc, _ = fit(t, m, m0, T)
    print(f" complete-data ETAS: n {pc['K']*b/(b-pc['alpha']):.3f} {pc}  ({time.time()-t0:.0f}s)", flush=True)
    pn, _ = fit(tr, mr, m0, T)
    bh = bvalue(mr, m0)
    print(f" naive ETAS (recorded): n {pn['K']*bh/(bh-pn['alpha']):.3f}  b_hat {bh:.3f} {pn}", flush=True)
    # raised cutoff
    for mcut in (2.5, 3.0):
        s = mr >= mcut
        pr, _ = fit(tr[s], mr[s], mcut, T)
        bh2 = bvalue(mr, mcut)
        # extrapolate productivity to m0: K0 = K_c * 10^{(b-alpha)(mcut-m0)}... n(m0) = K0 b/(b-alpha)
        nb = pr['K'] * 10 ** ((bh2 - pr['alpha']) * (mcut - m0)) * bh2 / (bh2 - pr['alpha'])
        print(f" cutoff {mcut}: n_app {pr['K']*bh2/(bh2-pr['alpha']):.3f}  n_extrap {nb:.3f} {pr}", flush=True)
