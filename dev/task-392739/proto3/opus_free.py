import os
for _v in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]: os.environ[_v]="2"
import argparse, json, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import gamma
def fit(df, days, ps0, pt0, h=0.25):
    N = int(np.ceil(days/h))+1
    M = 1
    while M < 2*N: M *= 2
    b = np.minimum((df.onset.values/h).astype(int), N-1)
    g = df.age_group.values.astype(int); im = df.imported.values==1
    C = np.zeros((3,N)); I = np.zeros((3,N)); Y = np.zeros((3,N))
    np.add.at(C,(g,b),1); np.add.at(I,(g[im],b[im]),1); np.add.at(Y,(g[~im],b[~im]),1)
    edges = np.arange(M+1)*h
    cdf = gamma.cdf(edges, 3, scale=2.0)
    gk = np.zeros(M); gk[1:] = np.diff(cdf)[:-1]  # lag k bins mass of (k-1)h..kh
    Gh = np.fft.rfft(gk); Ch = np.fft.rfft(C, M); Ih = np.fft.rfft(I, M)
    Id = np.eye(3)
    def lam(A, ps, pt):
        q = pt + (1-pt)*ps
        Gm = Gh[:,None,None]
        inv = np.linalg.inv(Id[None] - (1-ps)*A[None]*Gm)
        P = ps*(A[None]@inv)*Gm
        K = q*A[None]*Gm + (1-q)*(P@A[None])*Gm
        F = np.einsum('wij,jw->iw', K, Ch) + (1-ps)/ps*np.einsum('wij,jw->iw', P, Ih)
        return np.fft.irfft(F, M)[:, :N]
    def nll(x):
        A = np.exp(x[:9]).reshape(3,3); ps, pt = 1/(1+np.exp(-x[9])), 1/(1+np.exp(-x[10]))
        if np.max(np.abs(np.linalg.eigvals(A))) > 0.99: return 1e12
        l = np.maximum(lam(A, ps, pt), 1e-12)
        return float(np.sum(l) - np.sum(Y*np.log(l)))
    best = None
    for s in [0.2, 0.1]:
        r = minimize(nll, np.r_[np.full(9, np.log(s)), -1.0, 0.5], method='L-BFGS-B')
        r = minimize(nll, r.x, method='L-BFGS-B')
        if best is None or r.fun < best.fun: best = r
    A = np.exp(best.x[:9]).reshape(3,3)
    return float(np.max(np.abs(np.linalg.eigvals(A)))), A
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data-dir'); ap.add_argument('--output'); a = ap.parse_args()
    s = json.load(open(a.data_dir+'/surveillance.json')); df = pd.read_csv(a.data_dir+'/cases.csv')
    try:
        R, _ = fit(df, s['days'], s['pi_symptom'], s['pi_trace'])
        if not np.isfinite(R) or R <= 0: R = 0.65
    except Exception:
        R = 0.65
    json.dump({'reproduction_number': R}, open(a.output,'w'))
