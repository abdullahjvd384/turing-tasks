import os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, gen, est
from multiprocessing import Pool
from scipy.optimize import minimize_scalar
from run1 import SPECS

def fitpen(P, n_c, E_of, sSd, Q, lk, eta0, mask_fit):
    st = dict(eta=eta0.copy())
    def f(th):
        E_c = E_of(th) * mask_fit
        eta, mg = est.laplace(n_c * mask_fit, E_c, Q, np.exp(lk), st["eta"]); st["eta"] = eta
        ll = (n_c * mask_fit * eta - np.exp(eta) * E_c).sum() + th * sSd(mask_fit)
        return -(ll - 0.5 * np.exp(lk) * eta @ (Q @ eta))
    th = minimize_scalar(f, bounds=(-4, 0.5), method="bounded", options=dict(xatol=1e-3)).x
    f(th)
    return th, st["eta"]

def job(args):
    k, lk, blk = args
    spec = SPECS[k]
    s = gen.simulate(spec, 100 + k, sweeps=150)
    P = est.prep(s["x"], s["y"], spec["W"], spec["H"], s["rocks"], s["uns"])
    nC = P["ncx"] * P["ncy"]; Q = est.grid_Q(P["ncx"], P["ncy"])
    Bd, Bu = P["Bd"], P["Bu"]
    n_c = np.bincount(P["cd"][Bd], minlength=nC).astype(float)
    Sd, Su = est.S_vals(P, spec["R"]); cu = P["cu"][Bu]; su = Su[Bu]
    Sd_c = np.bincount(P["cd"][Bd], weights=Sd[Bd], minlength=nC)
    E_of = lambda th: np.bincount(cu, weights=P["wq"] * np.exp(th * su), minlength=nC)
    sSd = lambda m: (Sd_c * m).sum()
    ix, iy = np.divmod(np.arange(nC), P["ncy"])
    fold = ((ix * 5 // blk) % 2) * 2 + ((iy * 5 // blk) % 2)
    eta0 = np.full(nC, np.log(Bd.sum() / Bu.sum()))
    cv = 0.0
    for f in range(4):
        m = (fold != f).astype(float)
        th, eta = fitpen(P, n_c, E_of, sSd, Q, lk, eta0, m)
        h = 1 - m
        cv += (n_c * h * eta - np.exp(eta) * E_of(th) * h).sum() + th * sSd(h)
    th, eta = fitpen(P, n_c, E_of, sSd, Q, lk, eta0, np.ones(nC))
    Lam = (P["wq"] * np.exp(eta[P["cu"]])).sum()
    return k, lk, blk, cv, th, 1 - len(P["x"]) / Lam, spec["theta"], s["q"]

if __name__ == "__main__":
    jobs = [(k, lk, blk) for blk in (10, 20) for k in (0, 1, 2, 3) for lk in (0, 0.5, 1, 1.5, 2)]
    with Pool(4) as pool:
        for r in pool.imap(job, jobs):
            print("k=%d lk=%g blk=%d cv=%.1f th=%.3f q=%.3f | true th=%g q=%.3f" % r); sys.stdout.flush()
