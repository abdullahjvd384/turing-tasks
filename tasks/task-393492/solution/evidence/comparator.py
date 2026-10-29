"""Independent comparator: unrecorded earthquakes integrated out analytically (cascade-resolvent likelihood).

No latent events are imputed.  Each earthquake's expected recorded descendants reached through chains of unrecorded
earthquakes are summed in closed form: a recorded earthquake of magnitude m adds
    q K 10^(alpha (m - M0)) psi(s),   psi = f + n_u f*f + n_u^2 f*f*f + ...   (the resolvent of the unrecorded cascade),
with q = 10^(-b (Mr - M0)) the recorded share and n_u = (1 - q) E[K 10^(alpha (m - M0)) | M0 <= m < Mr] the mean
number of unrecorded direct aftershocks of an unrecorded earthquake; background earthquakes and their unrecorded
descendants add the constant q mu / (1 - n_u).  The recorded catalogue is fitted by maximum likelihood with this
intensity (the expectation of the true intensity over the unrecorded earthquakes given the recorded history before t,
in the prior; it ignores what the recorded history says about the unrecorded earthquakes beyond that).
The first-order term f is evaluated exactly; the higher-order terms come from an FFT convolution on a 1e-3 day grid
(cell masses of f, so mass is conserved) up to 90 days.

The prior-mean intensity is an approximation (recorded earthquakes also cluster through unrecorded common ancestors,
which it reads as direct productivity), so the fit is followed by a parametric-bootstrap bias correction: R catalogues
are simulated from the fitted complete process (own simulator, same length, M0 and Mr), refitted the same way, and the
mean error of the refits (branching ratio against the simulated value, background share against the share counted in
each simulation) is subtracted from the estimates.

Usage: python3 comparator.py --data-dir DIR --output FILE [--replicates R]
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import time

import numpy as np
from numba import njit
from scipy.optimize import minimize

H = 30.0
LN10 = np.log(10.0)
DT = 1e-3
HMAX = 90.0


def higher_order(c, p, nu):
    """Density (per day) of nu f*f + nu^2 f*f*f + ... on the grid cells, and its cumulative mass at cell edges."""
    N = int(HMAX / DT)
    e = np.arange(N + 1) * DT
    Z = 1.0 - (1.0 + H / c) ** (1.0 - p)
    Fc = np.where(e <= H, (1.0 - (1.0 + np.minimum(e, H) / c) ** (1.0 - p)) / Z, 1.0)
    w = np.diff(Fc)
    L = 1 << int(np.ceil(np.log2(2 * N)))
    W = np.fft.rfft(w, L)
    R = np.fft.irfft(nu * W * W / (1.0 - nu * W), L)[:N]
    R = np.maximum(R, 0.0)
    return R / DT, np.concatenate([[0.0], np.cumsum(R)])


@njit(cache=False)
def loglik(t, m, base, A, al, mr, c, p, H, dens, cum, DT, HMAX, T):
    n = t.size
    Z = 1.0 - (1.0 + H / c) ** (1.0 - p)
    pref = (p - 1.0) / c / Z
    N = dens.size
    ll = 0.0
    comp = base * T
    j0 = 0
    for i in range(n):
        while t[i] - t[j0] > HMAX:
            j0 += 1
        lam = base
        for j in range(j0, i):
            s = t[i] - t[j]
            if s > 0.0:
                v = 0.0
                if s <= H:
                    v = pref * np.exp(-p * np.log1p(s / c))
                k = int(s / DT)
                if k < N:
                    v += dens[k]
                lam += A * 10.0 ** (al * (m[j] - mr)) * v
        ll += np.log(lam)
        u = min(T - t[i], HMAX - 1e-9)
        F1 = (1.0 - (1.0 + min(u, H) / c) ** (1.0 - p)) / Z
        comp += A * 10.0 ** (al * (m[i] - mr)) * (F1 + cum[int(u / DT)])
    return ll - comp


def fit(rt, rm, T, m0, mr):
    b = 1.0 / (LN10 * (rm.mean() - mr))
    q = 10.0 ** (-b * (mr - m0))
    dl = mr - m0
    beta = b * LN10

    def unpack(x):
        mu, K, al, c, p = np.exp(x[0]), np.exp(x[1]), b / (1.0 + np.exp(-x[2])), np.exp(x[3]), 1.0 + np.exp(x[4])
        a = al * LN10
        Eh = beta / (beta - a) * (1.0 - np.exp(-(beta - a) * dl)) / (1.0 - np.exp(-beta * dl))
        return mu, K, al, c, p, (1.0 - q) * K * Eh

    def nll(x):
        mu, K, al, c, p, nu = unpack(x)
        if nu >= 0.97 or c > 1.0 or p > 3.0:
            return 1e15
        dens, cum = higher_order(c, p, nu)
        A = q * K * 10.0 ** (al * dl)
        return -loglik(rt, rm, q * mu / (1.0 - nu), A, al, mr, c, p, H, dens, cum, DT, HMAX, T)

    # two starts (rough complete-process values from the recorded rate); quasi-Newton on the transformed
    # parameters (finite-difference gradients), then a Nelder-Mead polish of the better optimum
    best = None
    for al0, n0 in ((0.4, 0.5), (0.6, 0.7)):
        K0 = n0 * (b - al0) / b
        mu0 = rt.size * (1.0 - n0) / (T * q)
        x0 = np.array([np.log(mu0), np.log(K0), -np.log(b / al0 - 1.0), np.log(0.005), np.log(0.15)])
        r = minimize(nll, x0, method="L-BFGS-B", options=dict(maxiter=400, ftol=1e-12, gtol=1e-6, eps=1e-6))
        if best is None or r.fun < best.fun:
            best = r
    r = minimize(nll, best.x, method="Nelder-Mead", options=dict(maxiter=800, xatol=1e-6, fatol=1e-6))
    if r.fun < best.fun:
        best = r
    mu, K, al, c, p, nu = unpack(best.x)
    n = K * b / (b - al)
    fbg = q * mu * T / rt.size
    return n, fbg, dict(mu=mu, K=K, alpha=al, c=c, p=p, n_unrecorded=nu, b=b, nll=best.fun)


def simulate(mu, K, al, b, c, p, T, m0, rng):
    """Complete ETAS catalogue (times, magnitudes, background flags), generation by generation."""
    beta = b * LN10
    Z = 1.0 - (1.0 + H / c) ** (1.0 - p)
    nb = rng.poisson(mu * T)
    gt = rng.uniform(0.0, T, nb); gm = m0 + rng.exponential(1.0 / beta, nb)
    ts, ms, bg = [gt], [gm], [np.ones(nb, bool)]
    while gt.size:
        par = np.repeat(np.arange(gt.size), rng.poisson(K * 10.0 ** (al * (gm - m0))))
        if par.size == 0:
            break
        u = rng.random(par.size) * Z
        tn = gt[par] + c * ((1.0 - u) ** (-1.0 / (p - 1.0)) - 1.0)
        gt = tn[tn < T]; gm = m0 + rng.exponential(1.0 / beta, gt.size)
        ts.append(gt); ms.append(gm); bg.append(np.zeros(gt.size, bool))
    t, m, g = np.concatenate(ts), np.concatenate(ms), np.concatenate(bg)
    o = np.argsort(t, kind="stable")
    return t[o], m[o], g[o]


def corrected(rt, rm, T, m0, mr, replicates=4, seed=2024):
    n0, f0, info = fit(rt, rm, T, m0, mr)
    rng = np.random.default_rng(seed)
    dn, df = [], []
    for _ in range(replicates):
        t, m, g = simulate(info["mu"], info["K"], info["alpha"], info["b"], info["c"], info["p"], T, m0, rng)
        rec = m >= mr
        ts, ms = t[rec], np.round(m[rec], 2)
        ns, fs, inf_s = fit(ts, ms, T, m0, mr)
        dn.append(ns - info["K"] * info["b"] / (info["b"] - info["alpha"]))
        df.append(fs - g[rec].mean())
    info.update(raw_branching_ratio=n0, raw_background_fraction=f0, bias_n=float(np.mean(dn)), bias_f=float(np.mean(df)),
                replicates=replicates)
    return n0 - float(np.mean(dn)), float(np.clip(f0 - np.mean(df), 0.0, 1.0)), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--replicates", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    net = json.load(open(os.path.join(a.data_dir, "network.json")))
    cat = np.loadtxt(os.path.join(a.data_dir, "catalog.csv"), delimiter=",", skiprows=1, ndmin=2)
    o = np.argsort(cat[:, 0], kind="stable")
    n, fbg, info = corrected(cat[o, 0], cat[o, 1], float(net["days"]), float(net["triggering_magnitude"]),
                             float(net["recording_magnitude"]), a.replicates)
    json.dump({"branching_ratio": n, "background_fraction": fbg}, open(a.output, "w"))
    print(json.dumps({"branching_ratio": n, "background_fraction": fbg, **info, "seconds": time.time() - t0}))


if __name__ == "__main__":
    main()
