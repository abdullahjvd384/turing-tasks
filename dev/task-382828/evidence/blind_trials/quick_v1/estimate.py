import argparse, json, os
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from scipy.special import log_ndtr

def main():
    p = argparse.ArgumentParser(); p.add_argument('--data-dir'); p.add_argument('--output')
    A = p.parse_args()
    df = pd.read_csv(os.path.join(A.data_dir, 'galaxies.csv'))
    sv = json.load(open(os.path.join(A.data_dir, 'survey.json')))
    mlim, c0, c1, sig = sv['mag_limit'], sv['cz_min'], sv['cz_max'], sv['sigma_v']
    cz = df.cz.values; m = df.mag.values; me = df.mag_err.values
    x = df.logw.values - 2.5; xe = df.logw_err.values
    # r grid
    r = np.linspace(max(10.0, c0 - 6*sig), c1 + 6*sig, 250)
    dr = r[1] - r[0]
    mu = 5*np.log10(r) + 15
    lw_pr = 2*np.log(r)
    # per-galaxy posterior weights over r (from cz) : N(cz|r) r^2
    lw = lw_pr[None, :] - 0.5*((cz[:, None] - r[None, :])/sig)**2
    # selection in cz per r
    psel_cz = norm.cdf((c1 - r)/sig) - norm.cdf((c0 - r)/sig)
    lsel_r = lw_pr + np.log(np.maximum(psel_cz, 1e-300))
    def nll(th):
        a, b, s0, s1 = th
        s = np.maximum(s0 + s1*x, 0.02)
        st = np.sqrt(s**2 + me**2 + (b*xe)**2)
        M = a + b*x
        z = (m[:, None] - M[:, None] - mu[None, :])/st[:, None]
        num = lw - 0.5*z**2
        ln = np.logaddexp.reduce(num, axis=1) - np.log(st)
        zd = (mlim - M[:, None] - mu[None, :])/st[:, None]
        ld = np.logaddexp.reduce(lsel_r[None, :] + log_ndtr(zd), axis=1)
        return -(ln - ld).sum()
    x0 = np.polyfit(x, m - (5*np.log10(np.maximum(cz, 100))+15), 1)
    th0 = [x0[1], x0[0], 0.4, 0.0]
    res = minimize(nll, th0, method="L-BFGS-B")
    pass
    a, b = res.x[:2]
    json.dump({'zero_point': float(a), 'slope': float(b)}, open(A.output, 'w'))
    print(res.x, res.fun)

if __name__ == '__main__':
    main()
