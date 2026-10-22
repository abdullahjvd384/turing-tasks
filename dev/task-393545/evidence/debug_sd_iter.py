"""Run the constrained-SD ECM for a few iterations on a saved free state and print what happens.
usage: python debug_sd_iter.py hidden_1 -0.3 6"""
import copy
import pickle
import sys

import numpy as np

import profile_v4 as P

name, rel, n_it = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
O = P._setup()
Z, AB, MS, off = P._load(O, name)
st = pickle.load(open(P.HERE / "logs" / f"pv4_state_{name}.pkl", "rb"))
em = copy.deepcopy(st["em"])
em.Z, em.AB, em.MS, em.off = Z, AB, MS, off
h, w = [x.copy() for x in st["h"]], st["w"].copy()
A, c = O.base_maps()
sd0 = P._value(O, A, h, w, "sd_encamped")
t = sd0 * (1 + rel)
print("free ll", st["ll"], "sd0", sd0, "t", t, flush=True)
for i in range(1, n_it + 1):
    ll, Ak, m, occ = O.frailty_estep(em, h, w, A, off)
    ti = sd0 + (t - sd0) * min(1.0, i / 20.0)
    h, w = P.con_mstep_sd_fast(O, A, c, h, w, m, Ak, ti)
    em.mstep(occ)
    print(i, "ll", round(ll, 2), "target", round(ti, 3), "sd", round(P._value(O, A, h, w, "sd_encamped"), 3),
          "mean", round(P._value(O, A, h, w, "mean_encamped"), 3), "w", np.round(w, 3), flush=True)
