"""Diagnostic: the reference chain started at the TRUE latent structure (or the wide start if OUT contains 'wide');
prints the law moments and the factorial moments of the imputed counts. usage: frozen.py DATA SWEEPS OUT [LAW_INNER]"""
import json, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tasks", "task-404488", "solution"))
import numpy as np
import estimate as E
data, sweeps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if len(sys.argv) > 4:
    E.LAW_INNER = int(sys.argv[4])
tr = json.load(open(os.path.join(data, "truth.json")))
init = None
if "wide" not in out:
    z = np.load(os.path.join(data, "latent.npz"))
    init = dict(lab=z["lab"], parent=z["parent"], x=z["x"], y=z["y"], A=tr["response_matrix"], c=tr["kernel"]["c"],
                g=tr["kernel"]["gamma"])
proj = None
if "lawfix" in out:                     # hold the salience law at the (grid-rounded) true pairs
    SG = E.SG; h = SG[1] - SG[0]
    ix = np.clip(np.rint(init["x"] / h).astype(np.int64), 0, SG.size - 1)
    iy = np.clip(np.rint(init["y"] / h).astype(np.int64), 0, SG.size - 1)
    pit = np.bincount(ix * SG.size + iy, minlength=SG.size ** 2) + 1e-9; pit = pit / pit.sum()
    proj = lambda pi: pit
r = E.fit(data, sweeps=sweeps, time_budget=1e9, init=init, level_fixed="lfix" in out, project=proj)
print("pj", r["pj"], "pdr", r["pdr"], "sig", r["sig"])
T = np.asarray(r["trace_law"])
f = lambda w: f"law Vc {w[0]:.3f} Vh {w[1]:.3f} corr {w[2]:.3f} | moments Vc {w[3]:.3f} Vh {w[4]:.3f} corr {w[5]:.3f}"
with open(out, "w") as fh:
    fh.write(f"pj {r['pj']:.4g} pdr {r['pdr']:.4g} sig {r['sig']}\n")
    fh.write(f"truth V {tr['salience_variance']} corr {tr['salience_correlation']:.3f}  inner {E.LAW_INNER}  {r['seconds']} s\n")
    for k in [0, 1, 5, 20, 50]:
        fh.write(f"sweep {k}: {f(T[k])}\n")
    for k in range(0, len(T), 100):
        fh.write(f"sweeps {k}-{k + 99}: {f(T[k:k + 100].mean(0))}\n")
print(open(out).read())
