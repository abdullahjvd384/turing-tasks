import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json, sys, time
from scipy.optimize import minimize
import hmm2
from sim import mfpt, make_case
from fit2 import init_theta

def run(m, th0, maxiter, ftol, tag, fix_s=None):
    t0 = time.time(); n = [0]
    bounds = None
    if fix_s is not None:
        th0 = th0.copy(); th0[-1] = np.log(fix_s)
        bounds = [(None, None)] * (len(th0) - 1) + [(np.log(fix_s),) * 2]
    def fg(th):
        n[0] += 1
        return m.nll(th)
    r = minimize(fg, th0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=maxiter, maxcor=20, ftol=ftol))
    print(f"[{tag}] {r.nit} it, {n[0]} evals, {time.time()-t0:.0f}s, nll {r.fun:.2f}", flush=True)
    return r.x

if __name__ == "__main__":
    name = sys.argv[1]; M = int(sys.argv[2]) if len(sys.argv) > 2 else 48
    meta = json.load(open(f"data_{name}/meta.json"))
    fs = meta["spec"]["s"] if ("fixs" in sys.argv and "spec" in meta) else None
    tagx = "_fixs" if fs else ""
    forces = meta["forces"]; truth = meta["truth_log10_mfpt"]
    QS, QE = (meta["qs"], meta["qe"]) if "qs" in meta else ((2.5, 9.5) if name == "C" else (3.0, 9.0))
    ys = [np.load(f"data_{name}/y_{i}.npy") for i in range(3)]
    T0 = time.time()
    m1 = hmm2.Model(M=M, blur=False, trap=True); m1.set_data(forces, ys)
    th = run(m1, init_theta(m1, forces, ys), 300, 1e-9, "stage1 trap", fs)
    np.save(f"data_{name}/theta3_trap_M{M}{tagx}.npy", th)
    Gf, Df, s = m1.functions(th)
    print("trap errs:", " ".join(f"{np.log10(mfpt(Gf, Df, float(k), QS, QE)) - tv:+.4f}" for k, tv in truth.items()), flush=True)
    m2 = hmm2.Model(M=M, blur=True); m2.set_data(forces, ys)
    th = run(m2, th, 300, 1e-10, "stage2 blur", fs)
    np.save(f"data_{name}/theta3_M{M}{tagx}.npy", th)
    print("total", round(time.time()-T0), "s")
    Gf, Df, s = m2.functions(th)
    if "spec" in meta:
        from family import G_of, D_of
        G, D = G_of(meta["spec"]), D_of(meta["spec"])
    else:
        G, D, Fc = make_case(name)
    q = np.linspace(1, 11, 11)
    print("s", round(float(s), 3), " G err:", np.round((Gf(q)-Gf(6.0)) - (G(q)-G(6.0)), 2))
    print("D fit/true:", np.round(Df(q)/D(q), 2))
    for k, tv in truth.items():
        F = float(k); v = np.log10(mfpt(Gf, Df, F, QS, QE))
        print(f"F={F:.2f} est {v:.3f} truth {tv:.3f} err {v-tv:+.4f}")
    np.save(f"data_{name}/theta3_M{M}{tagx}.npy", th)
