import numpy as np, json
from family import G_of, D_of, mfpt, KT
def ctmc_mfpt(G, D, F, qs, qe, M, scheme, L=12.0):
    h = L/M; x = (np.arange(M)+0.5)*h; xh = np.arange(1, M)*h
    U = G(x) - F/KT*x; a = D(xh)/h**2; dU = U[1:]-U[:-1]
    if scheme == "split": up, dn = a*np.exp(-dU/2), a*np.exp(dU/2)
    else:
        B = lambda z: np.where(np.abs(z) < 1e-8, 1-z/2, z/np.expm1(z))
        up, dn = a*B(dU), a*B(-dU)
    Q = np.zeros((M, M)); i = np.arange(M-1)
    Q[i, i+1] = up; Q[i+1, i] = dn; Q[i, i] -= up; Q[i+1, i+1] -= dn
    ie = int(np.floor(qe/h)); s0 = int(np.floor(qs/h))
    A = Q[:ie, :ie]; T = np.linalg.solve(A, -np.ones(ie))
    return T[s0]
for nm in ["E", "E2", "C"]:
    meta = json.load(open(f"data_{nm}/meta.json")); sp = meta.get("spec")
    if sp is None: continue
    G, D = G_of(sp), D_of(sp); Fc = sp["fc"]*KT
    for o in [sp["qry"][0], 0.0, sp["qry"][1]]:
        F = Fc+o; tc = np.log10(mfpt(G, D, F, sp["qs"], sp["qe"]))
        r = [f"{sch}{M}: {np.log10(ctmc_mfpt(G, D, F, sp['qs'], sp['qe'], M, sch))-tc:+.4f}" for sch in ("split", "sg") for M in (48, 64, 96)]
        print(nm, f"F={F:.2f}", " ".join(r))
