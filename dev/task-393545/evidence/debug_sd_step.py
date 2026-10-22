"""Debug one constrained-SD step on a saved free state. usage: python debug_sd_step.py hidden_1 -0.015"""
import copy
import math
import pickle
import sys

import numpy as np

import profile_v4 as P

name, rel = sys.argv[1], float(sys.argv[2])
O = P._setup()
Z, AB, MS, off = P._load(O, name)
st = pickle.load(open(P.HERE / "logs" / f"pv4_state_{name}.pkl", "rb"))
em = copy.deepcopy(st["em"])
em.Z, em.AB, em.MS, em.off = Z, AB, MS, off
h, w = st["h"], st["w"]
A, c = O.base_maps()
sd0 = P._value(O, A, h, w, "sd_encamped")
t = sd0 * (1 + rel)
ll, Ak, m, occ = O.frailty_estep(em, h, w, A, off)
print("sd0", sd0, "target", t, "w", np.round(w, 3))
muE, _ = P._mus(O, A, h)
print("muE nodes", np.round(muE, 2))
n = Ak.sum()
g = muE ** 2 - 2 * (w @ muE) * muE
g = g - w @ g
for eta in (-1e-1, -1e-2, -1e-3, 0, 1e-3, 1e-2, 1e-1):
    den = n + eta * g
    if np.any(den <= 0):
        print("w eta", eta, "infeasible"); continue
    ww = (Ak + 1e-9) / den
    ww /= ww.sum()
    print("w eta", eta, "sd", math.sqrt(max(ww @ muE ** 2 - (ww @ muE) ** 2, 0)))
CE = c[0]
mu = CE @ h[0]
G = (w * 2 * (mu - w @ mu)) @ CE
M = c[0] @ h[0] + c[1] @ h[1]
gstart = (Ak / M) @ c[0]
mE = m[0] + 1e-6
print("gstart range", gstart.min(), gstart.max(), "G range", G.min(), G.max(), "mE sum", mE.sum())
for eta in (-1e-1, -1e-2, -1e-3, -1e-4, 0, 1e-4, 1e-3, 1e-2, 1e-1):
    base = gstart + eta * (G - G @ h[0])
    bmin = base.min()
    lo, hi = -bmin + max(1e-12, 1e-12 * abs(bmin)), mE.sum() + abs(bmin) + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.sum(mE / (mid + base)) > 1.0:
            lo = mid
        else:
            hi = mid
    hh = mE / (0.5 * (lo + hi) + base)
    hh /= hh.sum()
    mu_ = CE @ hh
    print("h eta", eta, "sd", math.sqrt(max(w @ mu_ ** 2 - (w @ mu_) ** 2, 0)), "sum", hh.sum())
