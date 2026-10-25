import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json, sys, time
from scipy.optimize import minimize
import hmm2
from hmm2 import KT
from sim import mfpt, make_case

def init_theta(m, forces, ys, D0=0.5, s0=0.5):
    edges = np.linspace(0, m.L, 49); xc = 0.5*(edges[1:]+edges[:-1])
    acc = np.zeros(len(xc))
    for F, y in zip(forces, ys):
        h, _ = np.histogram(np.clip(y.ravel(), 0.01, m.L-0.01), edges, density=True)
        g = -np.log(np.maximum(h, 1e-4)) + F/KT*xc
        acc += g - np.interp(m.L/2, xc, g)
    gG = np.interp(m.kG, xc, acc/len(forces)); gG -= gG[m.gfix]
    return np.concatenate([np.delete(gG, m.gfix), np.log(D0)*np.ones(m.nD), [np.log(s0)]])

def fit(m, th0, maxiter=500, tag="", fix_s=None):
    t0 = time.time(); n = [0]
    def fg(th):
        n[0] += 1
        return m.nll(th)
    bounds = None
    if fix_s is not None:
        th0 = th0.copy(); th0[-1] = np.log(fix_s)
        bounds = [(None, None)] * (len(th0) - 1) + [(np.log(fix_s), np.log(fix_s))]
    r = minimize(fg, th0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=maxiter, maxcor=20))
    print(f"[{tag}] fit: {r.nit} it, {n[0]} evals, {time.time()-t0:.0f}s, nll {r.fun:.2f}, {r.message}", flush=True)
    return r.x

if __name__ == "__main__":
    name, mode = sys.argv[1], sys.argv[2]
    meta = json.load(open(f"data_{name}/meta.json"))
    forces = meta["forces"]; truth = meta["truth_log10_mfpt"]
    QS, QE = (meta["qs"], meta["qe"]) if "qs" in meta else ((2.5, 9.5) if name == "C" else (3.0, 9.0))
    ys = [np.load(f"data_{name}/y_{i}.npy") for i in range(3)]
    kw = dict(blur=(mode not in ("instant", "trap")), nD=(1 if mode == "constD" else 9), trap=(mode == "trap"))
    fixs = None
    for a in sys.argv[3:]:
        if a.startswith("M="): kw["M"] = int(a[2:])
        if a == "fixs": fixs = meta["spec"]["s"] if "spec" in meta else 0.5
    m = hmm2.Model(**kw); m.set_data(forces, ys)
    th = fit(m, init_theta(m, forces, ys), tag=f"{name}/{mode}", fix_s=fixs)
    mode = mode + ("_fixs" if fixs else "")
    np.save(f"data_{name}/theta2_{mode}{kw.get('M','')}.npy", th)
    Gf, Df, s = m.functions(th)
    if "spec" in meta:
        from family import G_of, D_of
        G, D = G_of(meta["spec"]), D_of(meta["spec"])
    else:
        G, D, Fc = make_case(name)
    q = np.linspace(1, 11, 11)
    print("s", round(float(s), 3))
    print("G err:", np.round((Gf(q)-Gf(6.0)) - (G(q)-G(6.0)), 2))
    print("D fit/true:", np.round(Df(q)/D(q), 2))
    for k, tv in truth.items():
        F = float(k); v = np.log10(mfpt(Gf, Df, F, QS, QE))
        print(f"F={F:.2f} est {v:.3f} truth {tv:.3f} err {v-tv:+.4f}")
    np.save(f"data_{name}/theta2_{mode}{kw.get('M','')}.npy", th)
