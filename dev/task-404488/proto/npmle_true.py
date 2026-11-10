"""NPMLE of the pair law on the reference's grid from the TRUE child counts (complete information, no label noise)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tasks", "task-404488", "solution"))
import numpy as np, pandas as pd
import estimate as E
data = sys.argv[1]; iters = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
if len(sys.argv) > 3:
    E.SG = np.r_[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
z = np.load(os.path.join(data, "latent.npz")); tr = json.load(open(os.path.join(data, "truth.json")))
ev = pd.read_csv(os.path.join(data, "calls.csv")); t = ev["time"].values; sp = ev["species"].values
A = np.asarray(tr["response_matrix"]); n = len(t)
lab, par = z["lab"], z["parent"]; rs = lab == 2
same = sp[rs] == sp[par[rs]]
nc = np.bincount(par[rs][same], minlength=n); nh = np.bincount(par[rs][~same], minlength=n)
keep = t < t.max() - 600
key = (sp[keep] * 1000 + nc[keep]) * 1000 + nh[keep]
uk, mult = np.unique(key, return_counts=True)
a = (uk // 1000) % 1000; b = uk % 1000; s = uk // 1000000
mc = np.diag(A)[s]; mh = (A.sum(0) - np.diag(A))[s]
gx = np.repeat(E.SG, E.SG.size); gy = np.tile(E.SG, E.SG.size)
pi = E.start_law(gx, gy); ex = np.empty(uk.size); ey = np.empty(uk.size)
for it in range(iters):
    pi = E.law_step(np.log(np.maximum(pi, 1e-300)), gx, gy, a, b, mc, mh, mult.astype(float), ex, ey)
    if it in (20, 100, 500, iters - 1):
        mx, my, vx, vy, cr = E.law_summary(pi, gx, gy)
        print(f"iter {it}: mean {mx:.3f} {my:.3f} Vc {vx:.3f} Vh {vy:.3f} corr {cr:.3f}   (truth {tr['salience_variance']}, {tr['salience_correlation']:.3f})")
