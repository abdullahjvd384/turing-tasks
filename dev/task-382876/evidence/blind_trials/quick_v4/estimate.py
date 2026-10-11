import argparse, json
import numpy as np, pandas as pd
from scipy import stats, optimize

def main():
    p = argparse.ArgumentParser(); p.add_argument('--data-dir'); p.add_argument('--output')
    a = p.parse_args()
    df = pd.read_csv(f"{a.data_dir}/cases.csv"); st = json.load(open(f"{a.data_dir}/study.json"))
    T = st['study_end_day']
    A = df.arrival.values; D = df.departure.values + 1; O = df.onset.values
    h = 0.25; grid = np.arange(0, T + 1, h) + h / 2; ng = len(grid)
    # unique (A,D,O) for speed
    key = pd.DataFrame({'A': A, 'D': D, 'O': O}).value_counts().reset_index()
    kA, kD, kO, cnt = key.A.values, key.D.values, key.O.values, key['count'].values
    M = (grid[None, :] >= kA[:, None]) & (grid[None, :] < kD[:, None])
    lag0 = kO[:, None] - grid[None, :]  # onset-day start minus infection time
    li = np.round((lag0 + h / 2) / h).astype(int) + ng  # index into lattice
    lat = (np.arange(2 * ng + 2 * int(1 / h) + 2) - ng) * h - h / 2
    step = int(round(1 / h)); pi = np.round((T + 1 - grid + h / 2) / h).astype(int) + ng
    best = None
    for fam in ('gamma', 'lognorm', 'weibull'):
        def cdf(x, th):
            x = np.maximum(x, 0)
            s, sc = np.exp(th[0]), np.exp(th[1])
            if fam == 'gamma': return stats.gamma.cdf(x, s, scale=sc)
            if fam == 'lognorm': return stats.lognorm.cdf(x, s, scale=sc)
            return stats.weibull_min.cdf(x, s, scale=sc)
        def nll(th):
            w = np.exp(th[2] * grid / 10 + th[3] * (grid / 10) ** 2) * M
            c = cdf(lat, th)
            pon = c[li + step] - c[li]
            pobs = c[pi][None, :]
            num = (w * pon).sum(1); den = (w * pobs).sum(1)
            return -(cnt * (np.log(num + 1e-300) - np.log(den + 1e-300))).sum()
        init = {'gamma': [np.log(4), np.log(1.5)], 'lognorm': [np.log(0.5), np.log(5)], 'weibull': [np.log(2), np.log(6)]}[fam]
        r = optimize.minimize(nll, init + [1.0, 0.0], method='Nelder-Mead', options={'maxiter': 3000, 'xatol': 1e-4, 'fatol': 1e-5})
        if best is None or r.fun < best[0]: best = (r.fun, fam, r.x)
    _, fam, th = best
    s, sc = np.exp(th[0]), np.exp(th[1])
    dist = {'gamma': stats.gamma(s, scale=sc), 'lognorm': stats.lognorm(s, scale=sc), 'weibull': stats.weibull_min(s, scale=sc)}[fam]
    out = {'median': float(dist.ppf(0.5)), 'q95': float(dist.ppf(0.95))}
    json.dump(out, open(a.output, 'w'))
    print(fam, best[0], th, out)

main()
