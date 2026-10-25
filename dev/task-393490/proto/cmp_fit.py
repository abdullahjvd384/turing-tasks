import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json, sys, time
from scipy.optimize import minimize
from cmp import Comparator, KT
from sim import mfpt, make_case

def init_cmp(m, forces, ys):
    # least-squares RBF fit to the pooled histogram free energy; D = 0.5; s = 0.5
    edges = np.linspace(0, m.L, 49); xc = 0.5*(edges[1:]+edges[:-1])
    acc = np.zeros(len(xc))
    for F, y in zip(forces, ys):
        h, _ = np.histogram(np.clip(y.ravel(), 0.01, m.L-0.01), edges, density=True)
        g = -np.log(np.maximum(h, 1e-4)) + F/KT*xc
        acc += g - g.mean()
    g = acc/len(forces)
    B = np.column_stack([np.exp(-0.5*((xc[:,None]-m.cent[None,:])/m.rbf_width)**2), xc-m.L/2])
    c = np.linalg.lstsq(B.T@B + 0.1*np.eye(B.shape[1]), B.T@g, rcond=None)[0]
    return np.concatenate([c, np.log(0.5)*np.ones(m.nD), [np.log(0.5)]])

if __name__ == "__main__":
    name = sys.argv[1]
    meta = json.load(open(f"data_{name}/meta.json"))
    forces = meta["forces"]; truth = meta["truth_log10_mfpt"]
    QS, QE = (meta["qs"], meta["qe"]) if "qs" in meta else ((2.5, 9.5) if name == "C" else (3.0, 9.0))
    ys = [np.load(f"data_{name}/y_{i}.npy") for i in range(3)]
    m = Comparator(); m.set_data(forces, ys)
    t0 = time.time(); n = [0]
    def fg(th):
        n[0] += 1
        return m.nll(th)
    r = minimize(fg, init_cmp(m, forces, ys), jac=True, method="L-BFGS-B", options=dict(maxiter=500, maxcor=20, ftol=1e-10))
    np.save(f"data_{name}/theta_cmp.npy", r.x)
    print(f"[cmp {name}] {r.nit} it, {n[0]} evals, {time.time()-t0:.0f}s, nll {r.fun:.2f}", flush=True)
    Gf, Df, s = m.functions(r.x)
    print("s", round(float(s), 3))
    for k, tv in truth.items():
        F = float(k); v = np.log10(mfpt(Gf, Df, F, QS, QE))
        print(f"F={F:.2f} est {v:.3f} truth {tv:.3f} err {v-tv:+.4f}")
