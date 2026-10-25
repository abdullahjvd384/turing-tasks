import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json, sys, time
from scipy.optimize import minimize
from hmm import Model, KT
from sim import mfpt, make_case

def init_theta(m, forces, ys):
    edges = np.linspace(0, m.L, 49); xc = 0.5*(edges[1:]+edges[:-1])
    acc = np.zeros(len(xc)); cnt = np.zeros(len(xc))
    for F, y in zip(forces, ys):
        h, _ = np.histogram(np.clip(y.ravel(), 0.01, m.L-0.01), edges, density=True)
        g = -np.log(np.maximum(h, 1e-4)) + F/KT*xc
        g -= np.interp(m.L/2, xc, g)
        acc += g; cnt += 1
    g = acc/cnt
    gG = np.interp(m.kG, xc, g); gG -= gG[m.gfix]
    return np.concatenate([np.delete(gG, m.gfix), np.log(0.5)*np.ones(m.nD), [np.log(0.5)]])

def fit(m, th0, maxiter=400):
    t0 = time.time(); n = [0]
    def fg(th):
        n[0] += 1
        v, g = m.nll(th)
        return v, g
    r = minimize(fg, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxcor=20))
    print(f"fit: {r.nit} it, {n[0]} evals, {time.time()-t0:.0f}s, nll {r.fun:.2f}, msg {r.message}")
    return r.x

if __name__ == "__main__":
    name = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else "blur"
    meta = json.load(open(f"data_{name}/meta.json"))
    forces = meta["forces"]; truth = meta["truth_log10_mfpt"]
    ys = [np.load(f"data_{name}/y_{i}.npy") for i in range(3)]
    m = Model(); m.set_data(forces, ys)
    th = fit(m, init_theta(m, forces, ys))
    Gf, Df, s = m.functions(th)
    G, D, Fc = make_case(name)
    q = np.linspace(1, 11, 11)
    print("s", s)
    print("G err (vs truth, aligned at 6):", np.round((Gf(q)-Gf(6.0)) - (G(q)-G(6.0)), 2))
    print("D fit/true:", np.round(Df(q)/D(q), 2))
    for k, tv in truth.items():
        F = float(k); v = np.log10(mfpt(Gf, Df, F, 3.0, 9.0))
        print(f"F={F:.2f} est {v:.3f} truth {tv:.3f} err {v-tv:+.4f}")
    np.save(f"data_{name}/theta_{mode}.npy", th)
