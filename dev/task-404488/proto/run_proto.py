"""Kill-fast prototype runs: the reference and crux shortcuts on one prototype file; appends one JSON line.

modes:
  ref      the reference (free bivariate law, wide start)
  scalar   one salience per call (law restricted to the diagonal x = y): #393474's model
  product  independent conspecific and heterospecific saliences (law projected onto product laws each sweep)
  warm     the free law from a near-Poisson start (mass 0.98 at (1, 1)), 300 sweeps
usage: python run_proto.py MODE DATA_DIR OUT.jsonl [SWEEPS] [SEED]
"""
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tasks", "task-404488", "solution"))
import numpy as np  # noqa: E402
import estimate as E  # noqa: E402

mode, data, out = sys.argv[1:4]
sweeps = int(sys.argv[4]) if len(sys.argv) > 4 else (300 if mode == "warm" else 600)
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
kw = dict(sweeps=sweeps, seed=seed, time_budget=1e9)
G = E.SG.size
if mode == "ref_fine":
    E.SG = np.r_[0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0,
                 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    G = E.SG.size
if mode == "ref_sq":
    def law0(gx, gy):
        w = np.where((gx <= 8.0) & (gy <= 8.0), 1.0, 0.0); return w / w.sum()
    kw["law0"] = law0
if mode == "indep":
    sys.path.insert(0, os.path.join(HERE, "..", "alt"))
    import independent as E  # noqa: F811
    kw = dict(sweeps=sweeps, seed=seed, time_budget=1e9)
if mode == "scalar":
    def law0(gx, gy):
        w = np.where((gx == gy) & (gx <= 8.0), 1.0, 0.0); w[0] += w.sum(); return w / w.sum()
    kw["law0"] = law0
elif mode == "product":
    def proj(pi):
        P = pi.reshape(G, G)
        return np.outer(P.sum(1), P.sum(0)).ravel()
    kw["project"] = proj
elif mode == "warm":
    def law0(gx, gy):
        w = np.where((gx <= 8.0) & (gy <= 8.0), 1.0, 0.0); w /= w.sum()
        w *= 0.02; w[(gx == 1.0) & (gy == 1.0)] += 0.98; return w
    kw["law0"] = law0
t = time.time()
o, r = E.estimate(data, **kw)
truth = json.load(open(os.path.join(data, "truth.json")))
A = np.asarray(o["response_matrix"]); At = np.asarray(truth["response_matrix"])
rec = dict(mode=mode, data=os.path.basename(os.path.normpath(data)), sweeps=sweeps, seed=seed,
           secs=round(time.time() - t, 1), maxA=float(np.abs(A - At).max()),
           rho=float(max(abs(np.linalg.eigvals(A))) - truth["spectral_radius"]),
           maxf=float(np.abs(np.asarray(o["response_fraction"]) - truth["response_fraction"]).max()),
           V=o["salience_variance"], Vt=truth["salience_variance"],
           relV=[o["salience_variance"][k] / truth["salience_variance"][k] - 1.0 for k in range(2)],
           corr=o["salience_correlation"], corr_t=truth["salience_correlation"],
           dcorr=o["salience_correlation"] - truth["salience_correlation"], c=r["c"], gamma=r["gamma"])
with open(out, "a") as fh:
    fh.write(json.dumps(rec) + "\n")
print(json.dumps(rec))
