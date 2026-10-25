import numpy as np, json, sys
import hmm2
from family import KT
def ctmc_mfpt_model(m, th, F, qs, qe):
    gG, gD, _ = m.unpack(th); G = m.BG @ gG; a = np.exp(m.BD @ gD) / m.h**2
    U = G - F/KT*m.x; dU = U[1:]-U[:-1]; up, dn = a*np.exp(-dU/2), a*np.exp(dU/2)
    M = m.M; Q = np.zeros((M, M)); i = np.arange(M-1)
    Q[i, i+1] = up; Q[i+1, i] = dn; Q[i, i] -= up; Q[i+1, i+1] -= dn
    ne = int(np.sum(m.x < qe))                    # transient: cells with centre below qe
    T = np.linalg.solve(Q[:ne, :ne], -np.ones(ne))
    return float(np.interp(qs, m.x[:ne], T))
for nm, f in [("E", "theta3_M48_fixs.npy"), ("E2", "theta3_M48_fixs.npy"), ("C", "theta3_M48.npy")]:
    meta = json.load(open(f"data_{nm}/meta.json")); th = np.load(f"data_{nm}/{f}")
    qs, qe = (meta["qs"], meta["qe"]) if "qs" in meta else (2.5, 9.5)
    m = hmm2.Model(M=48)
    print(nm, " ".join(f"F={float(k):.2f} {np.log10(ctmc_mfpt_model(m, th, float(k), qs, qe)) - tv:+.4f}" for k, tv in meta["truth_log10_mfpt"].items()))
