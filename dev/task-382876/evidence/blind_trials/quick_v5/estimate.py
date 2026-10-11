import argparse, json, os
import numpy as np, pandas as pd
from scipy import stats, optimize

KMAX = 22
U = (np.arange(40) + 0.5) / 40.0

def disc_probs(cdf):
    # g(k) = P(onset day - infection day = k), infection uniform within day
    x = np.arange(KMAX + 2)[:, None] - U[None, :]
    C = cdf(np.clip(x, 0, None)).mean(axis=1)  # E F(k - u)
    g = np.diff(C)  # g(k) for k=0..KMAX ; uses E[F(k+1-u)] - E[F(k-u)]
    g = np.clip(g, 1e-300, None)
    return g[:KMAX + 1], np.cumsum(g[:KMAX + 1])

FAMS = {
    'gengamma': (3, lambda p: stats.gengamma(np.exp(p[0]), np.exp(p[1]), scale=np.exp(p[2])), [0.5, 0.0, 1.5]),
    'lognorm': (2, lambda p: stats.lognorm(np.exp(p[0]), scale=np.exp(p[1])), [-0.7, 1.6]),
    'gamma': (2, lambda p: stats.gamma(np.exp(p[0]), scale=np.exp(p[1])), [1.0, 0.5]),
    'weibull': (2, lambda p: stats.weibull_min(np.exp(p[0]), scale=np.exp(p[1])), [0.8, 1.7]),
}

def fit(df, T, TB, fam, lam_pen=30.0, rr_pen=10.0):
    a = df.arrival.values; d = df.departure.values; o = df.onset.values
    key = pd.DataFrame({'a': a, 'd': d, 'o': o}).value_counts().reset_index()
    a = key.a.values; d = key.d.values; o = key.o.values; n = key['count'].values.astype(float)
    L = 21
    j = np.arange(L)
    S = a[:, None] + j[None, :]
    mask = S <= d[:, None]
    Sc = np.where(mask, S, 0)
    I = np.where(mask, j[None, :], 0)
    J = np.where(mask, d[:, None] - S, 0)
    K = o[:, None] - Sc
    validK = mask & (K >= 0) & (K <= KMAX)
    Kc = np.clip(K, 0, KMAX)
    R = np.clip(T - Sc, -1, KMAX)
    nl = TB + 1
    npf, mk, p0 = FAMS[fam]
    def unpack(th):
        return th[:npf], th[npf:npf + nl], th[npf + nl:npf + nl + L], th[npf + nl + L:]
    def core(th):
        pf, ll, A, B = unpack(th)
        try:
            g, G = disc_probs(mk(pf).cdf)
        except Exception:
            return None
        if not np.all(np.isfinite(g)):
            return None
        lw = ll[Sc] + A[I] + B[J]
        w = np.where(mask, np.exp(lw - lw.max()), 0.0)
        gk = np.where(validK, g[Kc], 0.0)
        Gx = np.where(R >= 0, G[np.clip(R, 0, KMAX)], 0.0)
        num = (w * gk).sum(1) + 1e-300
        den = (w * Gx).sum(1) + 1e-300
        val = -(n * (np.log(num) - np.log(den))).sum()
        dA2 = np.diff(A, 2); dB2 = np.diff(B, 2); dl2 = np.diff(ll, 2)
        val += lam_pen * (dl2 ** 2).sum() + rr_pen * ((dA2 ** 2).sum() + (dB2 ** 2).sum())
        val += 1e-3 * (A ** 2).sum() + 1e-3 * (B ** 2).sum() + 1e-4 * (ll ** 2).sum()
        dlw = n[:, None] * (-w * gk / num[:, None] + w * Gx / den[:, None])
        dlw = np.where(mask, dlw, 0.0)
        def d2T(x):
            r = np.zeros(len(x) + 2); r[:-2] += x; r[1:-1] -= 2 * x; r[2:] += x; return r
        gll = np.bincount(Sc[mask], dlw[mask], nl) + 2 * lam_pen * d2T(dl2) + 2e-4 * ll
        gA = np.bincount(I[mask], dlw[mask], L) + 2 * rr_pen * d2T(dA2) + 2e-3 * A
        gB = np.bincount(J[mask], dlw[mask], L) + 2 * rr_pen * d2T(dB2) + 2e-3 * B
        return val, np.concatenate([gll, gA, gB])
    def nll(th):
        c = core(th)
        if c is None:
            return 1e12, np.zeros_like(th)
        val, gr = c
        gp = np.zeros(npf)
        for i in range(npf):
            t2 = th.copy(); t2[i] += 1e-6
            c2 = core(t2)
            gp[i] = 0.0 if c2 is None else (c2[0] - val) / 1e-6
        return val, np.concatenate([gp, gr])
    th0 = np.concatenate([p0, 0.1 * np.arange(nl) - 2, np.zeros(L), np.zeros(L)])
    best = None
    res = optimize.minimize(nll, th0, method='L-BFGS-B', jac=True, options={'maxiter': 3000, 'maxfun': 10**6})
    res = optimize.minimize(nll, res.x, method='L-BFGS-B', jac=True, options={'maxiter': 3000, 'maxfun': 10**6})
    dist = mk(res.x[:npf])
    return nll(res.x)[0], npf, dist

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data-dir'); ap.add_argument('--output')
    ar = ap.parse_args()
    df = pd.read_csv(os.path.join(ar.data_dir, 'cases.csv'))
    st = json.load(open(os.path.join(ar.data_dir, 'study.json')))
    T = int(st['study_end_day']); TB = int(st['last_departure_day'])
    best = None
    for fam in FAMS:
        try:
            f, k, dist = fit(df, T, TB, fam)
        except Exception:
            continue
        aic = 2 * f + 2 * k
        if best is None or aic < best[0]:
            best = (aic, fam, dist)
    _, fam, dist = best
    out = {'median': float(dist.ppf(0.5)), 'q95': float(min(dist.ppf(0.95), 21.0))}
    with open(ar.output, 'w') as fh:
        json.dump(out, fh)
    print(fam, out)

if __name__ == '__main__':
    main()
