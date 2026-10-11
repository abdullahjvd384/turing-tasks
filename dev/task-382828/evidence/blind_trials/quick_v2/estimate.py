import argparse, json, os
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr

def main():
    p = argparse.ArgumentParser(); p.add_argument('--data-dir'); p.add_argument('--output')
    A = p.parse_args()
    d = pd.read_csv(os.path.join(A.data_dir, 'galaxies.csv'))
    s = json.load(open(os.path.join(A.data_dir, 'survey.json')))
    lim, sv = s['mag_limit'], s['sigma_v']
    cz = d.cz.values; mag = d.mag.values; me = d.mag_err.values
    lw = d.logw.values; le = d.logw_err.values
    # distance posterior grid given cz (prior r^2, uniform density)
    nr = 11; u = np.linspace(-3, 3, nr)
    r = np.maximum(cz[:, None] + sv * u[None, :], 50.0)
    wr = r**2 * np.exp(-0.5 * ((cz[:, None] - r) / sv)**2)
    wr /= wr.sum(1, keepdims=True)
    mu = 5 * np.log10(r) + 15                          # (n, nr)
    gx, gw = np.polynomial.hermite_e.hermegauss(20); gw = gw / gw.sum()

    def nll(th):
        a, b, ls0, ls1, m, lss = th
        ssd = np.exp(lss)
        eta = m + ssd * gx                              # (k,)
        sig = np.exp(ls0 + ls1 * (eta - 2.5))           # (k,)
        Mmean = a + b * (eta - 2.5)
        tot = np.sqrt(sig[None, :]**2 + me[:, None]**2)  # (n,k)
        # p(eta_obs|eta)
        le_ = -0.5 * ((lw[:, None] - eta[None, :]) / le[:, None])**2 - np.log(le[:, None])
        # mag likelihood marginal over r: (n,k,nr)
        z = (mag[:, None, None] - Mmean[None, :, None] - mu[:, None, :]) / tot[:, :, None]
        pm = np.einsum('nkr,nr->nk', np.exp(-0.5 * z * z), wr) / tot
        L = (pm * np.exp(le_)) @ gw
        zs = (lim - Mmean[None, :, None] - mu[:, None, :]) / tot[:, :, None]
        S = np.einsum('nkr,nr->nk', np.exp(log_ndtr(zs)), wr) @ gw
        return -np.sum(np.log(L + 1e-300) - np.log(S + 1e-300))

    x0 = np.array([-20.0, -7.0, np.log(0.4), 0.0, lw.mean(), np.log(lw.std())])
    # rough start for a: mean M - b*(eta-2.5)
    x0[0] = np.mean(mag - (5*np.log10(cz)+15) + 7.0*(lw-2.5))
    res = minimize(nll, x0, method='Powell', options={'maxfev': 600, 'xtol': 1e-3, 'ftol': 1e-6})
    pass
    json.dump({'zero_point': float(res.x[0]), 'slope': float(res.x[1])}, open(A.output, 'w'))
    print(res.x, res.fun)

if __name__ == '__main__':
    main()
