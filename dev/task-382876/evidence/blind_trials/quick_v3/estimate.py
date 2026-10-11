import argparse, json, os
import numpy as np, pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import minimize
import scipy.sparse as sp

def bbasis(x, lo, hi, n, deg=3):
    inner = np.linspace(lo, hi, n - deg + 1)
    knots = np.r_[[lo]*deg, inner, [hi]*deg]
    return BSpline.design_matrix(np.clip(x, lo, hi-1e-9), knots, deg).toarray()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data-dir'); ap.add_argument('--output')
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.data_dir, 'cases.csv'))
    st = json.load(open(os.path.join(a.data_dir, 'study.json')))
    T, TB = int(st['study_end_day']), int(st['last_departure_day'])
    h = 0.1; MAXI = 21.0
    K = int(round((TB+1)/h)); J = int(round(MAXI/h))
    t = (np.arange(K)+0.5)*h; u = (np.arange(J)+0.5)*h
    O = T+1
    # onset day index for each (k,j)
    od = np.floor(t[:, None] + u[None, :]).astype(int)
    valid = od <= T
    grp = df.groupby(['arrival', 'departure', 'onset']).size().reset_index(name='n')
    ka = (grp.arrival.values/h).round().astype(int); kd = ((grp.departure.values+1)/h).round().astype(int)
    oo = grp.onset.values; nn = grp.n.values.astype(float)
    Bl = bbasis(t, 0, TB+1, 10); Bg = bbasis(u, 0, MAXI, 16)
    nl, ng = Bl.shape[1], Bg.shape[1]
    D2l = np.diff(np.eye(nl), 2, axis=0); D2g = np.diff(np.eye(ng), 2, axis=0)
    rows = np.repeat(np.arange(K), J); cols = od.ravel(); vm = valid.ravel()
    jj = np.tile(np.arange(J), K)
    P = sp.csr_matrix((np.ones(vm.sum()), (rows[vm]*O+cols[vm], jj[vm])), shape=(K*O, J))
    def nll(p):
        cl, cg = p[:nl], p[nl:]
        lam = np.exp(Bl @ cl); lg = Bg @ cg; g = np.exp(lg - lg.max()); g /= g.sum()
        M = (P @ g).reshape(K, O)
        A = lam[:, None]*M
        C = np.vstack([np.zeros(O), np.cumsum(A, 0)])
        Sc = np.r_[0, np.cumsum(lam*M.sum(1))]
        num = C[kd, oo] - C[ka, oo]; den = Sc[kd] - Sc[ka]
        ll = np.sum(nn*(np.log(np.maximum(num, 1e-300)) - np.log(den)))
        return -ll + 5.0*np.sum((D2l@cl)**2) + 2.0*np.sum((D2g@cg)**2)
    p0 = np.r_[np.linspace(0, 3, nl), -0.5*((np.linspace(0, MAXI, ng)-5)/3)**2]
    r = minimize(nll, p0, method='L-BFGS-B', options={'maxiter': 3000, 'maxfun': 200000})
    lg = Bg @ r.x[nl:]; g = np.exp(lg-lg.max()); g /= g.sum()
    cdf = np.cumsum(g); edges = np.arange(1, J+1)*h
    q = lambda p: float(np.interp(p, np.r_[0, cdf], np.r_[0, edges]))
    json.dump({'median': q(0.5), 'q95': q(0.95)}, open(a.output, 'w'))
main()
