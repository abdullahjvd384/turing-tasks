import numpy as np, pandas as pd
from scipy.optimize import least_squares

def load(path):
    d = pd.read_csv(path)
    d = d.sort_values(['day', 'minute'])
    ndays = d.day.max() + 1
    p = d.price.values.reshape(ndays, 391).astype(float)
    return p

def clean_returns(p):
    r = np.diff(np.log(p), axis=1)          # (D, 390)
    D, M = r.shape
    # daily bipower level
    bv = (np.pi / 2) * np.mean(np.abs(r[:, 1:]) * np.abs(r[:, :-1]), axis=1)
    bv = np.maximum(bv, 1e-300)
    # seasonality: robust per-minute scale relative to daily level
    s2 = np.median(r ** 2 / bv[:, None], axis=0) / 0.4549  # median of chi2_1 = 0.4549
    s2 = s2 / s2.mean()
    # smooth seasonality lightly
    k = np.ones(5) / 5
    s2p = np.convolve(np.pad(s2, 2, mode='edge'), k, mode='valid')
    s2 = s2p / s2p.mean()
    # local level: rolling bipower over +-1 day
    bvl = pd.Series(bv).rolling(3, center=True, min_periods=1).median().values
    sd = np.sqrt(bvl[:, None] * s2[None, :])
    z = r / sd
    jump = np.abs(z) > 5.0
    r2 = r ** 2
    r2[jump] = (sd ** 2)[jump]
    # noise estimate from first-order autocovariance (rolling 21 days)
    rr = r.copy(); rr[jump] = 0.0
    ac = -np.mean(rr[:, 1:] * rr[:, :-1], axis=1)
    om2 = pd.Series(ac).rolling(21, center=True, min_periods=1).mean().values
    om2 = np.maximum(om2, 0.0)
    r2c = r2 - 2 * om2[:, None]
    return r2c, s2

def block_logrv(r2c, s2, bs):
    D, M = r2c.shape
    nb = M // bs
    x = r2c[:, :nb * bs].reshape(D, nb, bs).sum(2)
    w = s2[:nb * bs].reshape(nb, bs).sum(1)
    x = x / w[None, :]
    x = x.ravel()
    floor = np.percentile(x[x > 0], 0.5)
    x = np.maximum(x, floor)
    return np.log(x)

def G(k, H):
    a = 2 * H
    k = np.asarray(k, float)
    return ((k + 1) ** (a + 2) - 2 * k ** (a + 2) + np.abs(k - 1) ** (a + 2) - 2) / ((a + 1) * (a + 2))

def variogram(y, K):
    return np.array([np.mean((y[k:] - y[:-k]) ** 2) for k in range(1, K + 1)])

def fit(V, ks):
    def res(th):
        e, lB, H = th
        m = e + np.exp(lB) * G(ks, H)
        return (V - m) / V
    best = None
    for H0 in (0.05, 0.15, 0.3, 0.5):
        sol = least_squares(res, [V[0] * 0.5, np.log(V[0] * 0.5), H0],
                            bounds=([0, -30, 0.005], [np.inf, 10, 0.995]))
        if best is None or sol.cost < best.cost:
            best = sol
    return best.x
