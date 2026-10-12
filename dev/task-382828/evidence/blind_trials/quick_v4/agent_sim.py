import numpy as np, pandas as pd, json, os, sys
from scipy import stats

def eps_draw(kind, eta, rng):
    x = eta - 2.5; n = eta.size
    if kind == 'G':
        return (0.42 - 0.25*x) * rng.standard_normal(n)
    if kind in ('SK', 'SKN'):
        al = 5.0 if kind == 'SK' else -5.0
        dl = al/np.sqrt(1+al*al)
        z = dl*np.abs(rng.standard_normal(n)) + np.sqrt(1-dl*dl)*rng.standard_normal(n)
        z = (z - dl*np.sqrt(2/np.pi))/np.sqrt(1-2*dl*dl/np.pi)
        return np.clip(0.42 - 0.3*x, 0.1, None) * z
    if kind == 'MIX':
        s = np.where(rng.random(n) < 0.8, 0.25, 0.8)
        return s*(1-0.5*x) * rng.standard_normal(n)
    if kind == 'GAM':
        k = 3.0
        z = (rng.gamma(k, 1, n) - k)/np.sqrt(k)
        return np.clip(0.4 + 0.3*x, 0.1, None)*z
    if kind == 'T':
        return 0.3*(1-0.6*x)*rng.standard_t(4, n)
    if kind == 'VSK':   # skew changes sign with eta
        al = np.clip(-15*x, -6, 6)
        dl = al/np.sqrt(1+al*al)
        z = dl*np.abs(rng.standard_normal(n)) + np.sqrt(1-dl*dl)*rng.standard_normal(n)
        z = (z - dl*np.sqrt(2/np.pi))/np.sqrt(1-2*dl*dl/np.pi)
        return 0.4*z
    if kind == 'UNI':
        return (0.5 - 0.3*x)*(rng.random(n)*2-1)*np.sqrt(3)
    if kind == 'LAP':
        return (0.35 - 0.2*x)*rng.laplace(0, 1/np.sqrt(2), n)
    raise ValueError

def eta_draw(kind, n, rng):
    if kind == 'N':
        return 2.25 + 0.2*rng.standard_normal(n)
    if kind == 'SCH':  # steep faint end: eta = 2.75 - gamma-like tail
        return 2.72 - rng.gamma(2.0, 0.17, n) + 0.04*rng.standard_normal(n)
    if kind == 'BI':
        return np.where(rng.random(n) < 0.7, 2.15 + 0.15*rng.standard_normal(n), 2.55 + 0.1*rng.standard_normal(n))
    raise ValueError

def simulate(seed, skind, ekind, N=11000, a=-19.85, b=-7.0, mlim=15.5, czmin=1000., czmax=15000., sv=160., swmax=0.06):
    rng = np.random.default_rng(seed)
    rmax = czmax + 6*sv
    rows = []; tot = 0
    while tot < N:
        n = 2_000_000
        r = rmax*rng.random(n)**(1/3)
        eta = eta_draw(ekind, n, rng)
        m0 = a + b*(eta-2.5) + 5*np.log10(r) + 15
        pre = m0 < mlim + 4.0
        r = r[pre]; eta = eta[pre]; m0 = m0[pre]; n = r.size
        M = eps_draw(skind, eta, rng)
        sm = np.round(rng.uniform(0.03, 0.08, n), 3)
        sw = np.round(np.exp(rng.uniform(np.log(swmax/4), np.log(swmax), n)), 4)
        m = m0 + M + sm*rng.standard_normal(n)
        cz = r + sv*rng.standard_normal(n)
        w = eta + sw*rng.standard_normal(n)
        k = (m <= mlim) & (cz >= czmin) & (cz <= czmax)
        rows.append(np.c_[cz[k], m[k], sm[k], w[k], sw[k]]); tot += k.sum()
    X = np.vstack(rows)[:N]
    df = pd.DataFrame(X, columns=['cz', 'mag', 'mag_err', 'logw', 'logw_err'])
    df.insert(0, 'galaxy', np.arange(1, N+1))
    info = dict(mag_limit=mlim, cz_min=czmin, cz_max=czmax, sigma_v=sv)
    # truth quantiles by MC
    q = []
    for e in (2.3, 2.7):
        z = eps_draw(skind, np.full(2_000_000, e), rng)
        q.append([float(np.percentile(z, 10)), float(np.percentile(z, 90)), float(z.mean())])
    return df, info, dict(a=a, b=b, q=q)
