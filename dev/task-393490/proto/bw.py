import numpy as np, math
from scen import *
import ref
from scipy.linalg import expm
sc = scenario_A(); sc["nobs"]=2000
ys, xs = make(sc, 1)
m = ref.Model(ys, sc["forces"], sc["dt"])
th = m.init(ys)
G, lnD, sig = m.build(th)
print("D range", np.exp(lnD).min(), np.exp(lnD).max(), "G range", G.min(), G.max(), "sig", sig)
for f in sc["forces"]:
    U = G - f*m.x/4.11
    Q = ref.generator if hasattr(ref,'generator') else None
    from model import generator
    Q = generator(U, np.exp(lnD), m.h)
    P = expm(Q*sc["dt"])
    idx = np.argwhere(P > 1e-14); print("w(1e-14)", np.abs(idx[:,0]-idx[:,1]).max(), end=" ")
    # tail mass based
    n = m.n; ws = []
    for r in range(n):
        for w in range(n):
            if P[r, max(0,r-w):r+w+1].sum() > 1 - 1e-10: ws.append(w); break
    print("w(tail1e-10)", max(ws))
