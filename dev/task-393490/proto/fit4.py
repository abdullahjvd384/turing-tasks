import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json, sys, time
from scipy.optimize import minimize
from scipy.interpolate import CubicSpline
import hmm2
from family import G_of, D_of, mfpt
from fit2 import init_theta
from fit3 import run

name = sys.argv[1]; M1 = int(sys.argv[2]); M2 = int(sys.argv[3]); it2 = int(sys.argv[4]) if len(sys.argv) > 4 else 300
meta = json.load(open(f"data_{name}/meta.json")); forces = meta["forces"]; truth = meta["truth_log10_mfpt"]
QS, QE = meta["qs"], meta["qe"]; fs = meta["spec"]["s"]
ys = [np.load(f"data_{name}/y_{i}.npy") for i in range(3)]
G, D = G_of(meta["spec"]), D_of(meta["spec"])
T0 = time.time()
m1 = hmm2.Model(M=M1, blur=True); m1.set_data(forces, ys)
th = run(m1, init_theta(m1, forces, ys, s0=fs), 400, 1e-9, f"exact M{M1}", fs)
Gf, Df, s = m1.functions(th)
print("M1 errs:", " ".join(f"{np.log10(mfpt(Gf, Df, float(k), QS, QE)) - tv:+.4f}" for k, tv in truth.items()), flush=True)
m2 = hmm2.Model(M=M2, blur=True); m2.set_data(forces, ys)
th = run(m2, th, it2, 1e-10, f"exact M{M2}", fs)
print("total", round(time.time()-T0), "s")
Gf, Df, s = m2.functions(th)
for k, tv in truth.items():
    F = float(k); v = np.log10(mfpt(Gf, Df, F, QS, QE))
    print(f"F={F:.2f} est {v:.3f} truth {tv:.3f} err {v-tv:+.4f}")
