import argparse, json, os
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

def fit(y, s):
    t = y / s
    edges = np.concatenate([[-np.inf], np.arange(-3.0, 4.01, 0.25), [np.inf]])
    J = len(edges) - 1
    jb = np.searchsorted(edges, t, side='right') - 1
    nj = np.bincount(jb, minlength=J).astype(float)
    lo, hi = np.percentile(y, 0.5), np.percentile(y, 99.5)
    th = np.linspace(lo - 0.3, hi + 0.3, 70)
    K = len(th)
    phi = norm.pdf((y[:, None] - th[None, :]) / s[:, None]) / s[:, None]  # n x K
    m = th[None, :] / s[:, None]
    C = norm.cdf(edges[None, None, :] - m[:, :, None])  # n x K x J+1
    P = np.diff(C, axis=2)  # n x K x J
    lam = 1e-5
    def f(x):
        a = x[:K]; b = np.concatenate([[0.0], x[K:]])
        w = np.exp(a - a.max()); w /= w.sum(); eb = np.exp(b)
        A = phi @ w
        Q = P @ eb  # n x K
        D = Q @ w
        ll = b[jb].sum() + np.log(A).sum() - np.log(D).sum()
        gw = (phi / A[:, None]).sum(0) - (Q / D[:, None]).sum(0)
        ga = w * (gw - (w * gw).sum())
        R = np.einsum('ikj,k->ij', P, w) / D[:, None]
        gb = nj - eb * R.sum(0)
        # smoothness penalty on a
        d2 = np.diff(a, 2); pen = lam * len(y) * (d2 ** 2).sum() * 0.01
        gpen = np.zeros(K); gd = 2 * lam * len(y) * 0.01 * d2
        gpen[:-2] += gd; gpen[1:-1] -= 2 * gd; gpen[2:] += gd
        return -(ll) + pen, -np.concatenate([ga, gb[1:]]) + np.concatenate([gpen, np.zeros(J - 1)])
    x0 = np.concatenate([-0.5 * ((th - y.mean()) / max(y.std(), .1)) ** 2, np.zeros(J - 1)])
    r = minimize(f, x0, jac=True, method='L-BFGS-B', options={'maxiter': 5000, 'maxfun': 10000})
    a = r.x[:K]; w = np.exp(a - a.max()); w /= w.sum()
    return float(w @ th), r, np.exp(np.concatenate([[0.0], r.x[K:]]))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data-dir'); ap.add_argument('--output')
    a = ap.parse_args()
    d = pd.read_csv(os.path.join(a.data_dir, 'studies.csv'))
    mu, r, p = fit(d['estimate'].to_numpy(float), d['std_error'].to_numpy(float))
    with open(a.output, 'w') as fh:
        json.dump({'mean_effect': mu}, fh)
