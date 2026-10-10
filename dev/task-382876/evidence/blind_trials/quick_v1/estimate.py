import argparse, json, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import minimize

SMAX = 21.0
DT = 0.1

def bbasis(x, lo, hi, nb, k=3):
    inner = np.linspace(lo, hi, nb - k + 1)
    t = np.r_[[lo] * k, inner, [hi] * k]
    return BSpline.design_matrix(np.clip(x, lo, hi - 1e-9), t, k).toarray()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir'); ap.add_argument('--output')
    a = ap.parse_args()
    df = pd.read_csv(f"{a.data_dir}/cases.csv")
    T = int(json.load(open(f"{a.data_dir}/study.json"))['study_end_day'])
    # narrow exposure windows carry most information and are least sensitive to the
    # within-window epidemic-curve shape; widen the cut only if too few cases remain
    w = df.exposure_end - df.exposure_start
    for cut in (2, 3, 4, 6, 21):
        if (w <= cut).sum() >= 300: break
    df = df[w <= cut]
    es = df.exposure_start.values.astype(int); ee = df.exposure_end.values.astype(int); on = df.onset.values.astype(int)
    nt = int(round((T + 1) / DT)); r = int(round(1 / DT))
    tmid = (np.arange(nt) + 0.5) * DT
    # incubation density on fine grid ds = DT/2 so cdf at offsets (o - t_mid) is on grid points
    ds = DT / 2
    sg = (np.arange(int(SMAX / ds)) + 0.5) * ds
    nf = 14; Bf = bbasis(sg, 0, SMAX, nf)
    ng = max(8, int((T + 1) / 4)); Bg = bbasis(tmid, 0, T + 1, ng)
    O = np.arange(T + 1)
    # offsets: o - tmid and o+1 - tmid in units of ds
    def cdf_at(Fc, x):
        idx = np.clip(np.round(x / ds).astype(int), 0, len(Fc) - 1)
        return np.where(x <= 0, 0.0, Fc[idx])
    X0 = O[None, :] - tmid[:, None]; X1 = X0 + 1
    XT = (T + 1) - tmid
    si = (es * r); ei = ((ee + 1) * r)
    def nll(p):
        cf = p[:nf]; cg = p[nf:]
        lf = Bf @ cf; lf -= lf.max(); f = np.exp(lf); f /= f.sum()
        Fc = np.r_[0.0, np.cumsum(f)]  # Fc[j] = F(j*ds)
        g = np.exp(np.clip(Bg @ cg, -50, 50))
        M = cdf_at(Fc, X1) - cdf_at(Fc, X0)
        C = np.vstack([np.zeros(T + 1), np.cumsum(g[:, None] * M, 0)])
        D = np.r_[0.0, np.cumsum(g * cdf_at(Fc, XT))]
        num = C[ei, on] - C[si, on]; den = D[ei] - D[si]
        ll = np.sum(np.log(np.maximum(num, 1e-300))) - np.sum(np.log(den))
        pen = 2.0 * np.sum(np.diff(cf, 2) ** 2) + 2.0 * np.sum(np.diff(cg, 2) ** 2)
        return -ll + pen
    # init: lognormal-ish f, exponential growth g
    cf0 = np.log(np.maximum(np.exp(-0.5 * ((np.log(np.linspace(0.3, 21, nf)) - np.log(5)) / 0.5) ** 2), 1e-6))
    cg0 = 0.1 * np.linspace(0, T + 1, ng)
    p0 = np.r_[cf0, cg0]
    # stage 1: log-normal incubation (2 params) + curve, used to initialise the spline fit
    from scipy.stats import lognorm
    def cf_from(m, sd):
        lp = lognorm.logpdf(sg, sd, scale=np.exp(m))
        return np.linalg.lstsq(Bf, np.maximum(lp, lp.max() - 30), rcond=None)[0]
    best = None
    for m0 in (np.log(2), np.log(4), np.log(7)):
        r1 = minimize(lambda q: nll(np.r_[cf_from(q[0], np.exp(q[1])), q[2:]]), np.r_[m0, np.log(0.5), cg0],
                      method='L-BFGS-B', options={'maxiter': 500})
        if best is None or r1.fun < best.fun: best = r1
    p0 = np.r_[cf_from(best.x[0], np.exp(best.x[1])), best.x[2:]]
    res = minimize(nll, p0, method='L-BFGS-B', options={'maxiter': 3000, 'maxfun': 200000})
    cf = res.x[:nf]; lf = Bf @ cf; f = np.exp(lf - lf.max()); f /= f.sum()
    Fc = np.r_[0.0, np.cumsum(f)]; grid = np.r_[0.0, sg + ds / 2]
    q = lambda p: float(np.interp(p, Fc, grid))
    json.dump({'median': q(0.5), 'q95': q(0.95)}, open(a.output, 'w'))

if __name__ == '__main__':
    main()
