import os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, gen, est
from multiprocessing import Pool
from scipy.optimize import minimize_scalar
from run1 import SPECS

def job(args):
    k, lk = args
    spec = SPECS[k]
    s = gen.simulate(spec, 100 + k, sweeps=150)
    P = est.prep(s["x"], s["y"], spec["W"], spec["H"], s["rocks"], s["uns"])
    nC = P["ncx"] * P["ncy"]; Q = est.grid_Q(P["ncx"], P["ncy"])
    Bd, Bu = P["Bd"], P["Bu"]
    n_c = np.bincount(P["cd"][Bd], minlength=nC).astype(float)
    R = spec["R"]
    Sd, Su = est.S_vals(P, R); cu = P["cu"][Bu]; su = Su[Bu]; sSd = Sd[Bd].sum()
    st = dict(eta=np.full(nC, np.log(Bd.sum() / (Bu.sum()))))
    def f(th, mode):
        E_c = np.bincount(cu, weights=P["wq"] * np.exp(th * su), minlength=nC)
        eta, mg = est.laplace(n_c, E_c, Q, np.exp(lk), st["eta"]); st["eta"] = eta
        if mode == "marg":
            return -(mg + th * sSd)
        ll = (n_c * eta - np.exp(eta) * E_c).sum() + th * sSd  # profile PL at the penalised mode
        return -(ll - 0.5 * np.exp(lk) * eta @ (Q @ eta))
    out = []
    for mode in ("marg", "pen"):
        th = minimize_scalar(lambda t: f(t, mode), bounds=(-4, 0.5), method="bounded").x
        f(th, mode)
        Lam = (P["wq"] * np.exp(st["eta"][P["cu"]])).sum()
        out.append((mode, th, 1 - len(P["x"]) / Lam))
    return k, lk, spec["theta"], s["q"], out

if __name__ == "__main__":
    jobs = [(k, lk) for k in (0, 1) for lk in (-1, 1, 2, 3, 4, 5, 6)]
    with Pool(4) as pool:
        for k, lk, th0, q0, out in pool.imap(job, jobs):
            print(k, lk, "true", th0, round(q0, 3), [(m, round(t, 3), round(q, 3)) for m, t, q in out]); sys.stdout.flush()
