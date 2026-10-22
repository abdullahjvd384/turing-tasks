"""Continue a saved profile free fit for N more EM iterations and report how much the log-likelihood still rises.
usage: python continue_free.py hidden_1 150"""
import copy
import pickle
import sys

import numpy as np

import profile_v4 as P

name, n_more = sys.argv[1], int(sys.argv[2])
O = P._setup()
Z, AB, MS, off = P._load(O, name)
st = pickle.load(open(P.HERE / "logs" / f"pv4_state_{name}.pkl", "rb"))
em = copy.deepcopy(st["em"])
em.Z, em.AB, em.MS, em.off = Z, AB, MS, off
h, w = st["h"], st["w"]
A, c = O.base_maps()
n = len(off) - 1
print("start ll", st["ll"], O.summarise(h, w, em), flush=True)
for it in range(n_more):
    ll, Ak, m, occ = O.frailty_estep(em, h, w, A, off)
    h, w = O.mstep_base(m, Ak, c, h), Ak / n
    em.mstep(occ)
    if it % 10 == 0:
        print(it, round(ll, 3), round(ll - st["ll"], 3), {k: round(v, 3) for k, v in O.summarise(h, w, em).items()},
              flush=True)
