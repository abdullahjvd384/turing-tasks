import sys, time, numpy as np
sys.path.insert(0, "../../../tasks/task-393490/tests")
import generate_data as g
from specs_v2 import SPECS
KT = 4.11
for name, sp in SPECS.items():
    G, D = g.G_of(sp), g.D_of(sp); Fc = sp["fc"]*KT
    obs = [Fc+o for o in sp["obs"]]; qry = [Fc+o for o in sp["qry"]]
    k12, k21 = 1/sp["tau12"], 1/sp["tau21"]; lam = sp["lam"]; p1 = k21/(k12+k21)
    t0 = time.time()
    Tt = {F: g.mfpt_switch(G, D, F, sp["qs"], sp["qe"], lam, k12, k21) for F in obs+qry}
    dt = time.time()-t0
    Ta = {F: g.mfpt(G, lambda q: D(q)*(p1+(1-p1)*lam), F, sp["qs"], sp["qe"]) for F in obs+qry}
    c = np.mean([np.log10(Tt[F]/Ta[F]) for F in obs])
    e1d = [np.log10(Ta[F]) + c - np.log10(Tt[F]) for F in qry]
    Tq = {F: p1*g.mfpt(G, D, F, sp["qs"], sp["qe"]) + (1-p1)*g.mfpt(G, lambda q: D(q)*lam, F, sp["qs"], sp["qe"]) for F in qry}
    # convergence: NT vs 2NT Richardson already; compare with n=2000 to see the extrapolation stability
    chk = abs(np.log10(g.mfpt_switch(G, D, qry[0], sp["qs"], sp["qe"], lam, k12, k21, n=2000)/Tt[qry[0]]))
    b = g.bounds(G, D, obs, sp["qs"], sp["qe"])
    print(f"{name}: rec {[round(np.log10(Tt[F]),2) for F in obs]} qry {[round(np.log10(Tt[F]),3) for F in qry]} | 1D-cal err {e1d[0]:+.3f} {e1d[1]:+.3f} | quenched {np.log10(Tq[qry[0]]/Tt[qry[0]]):+.2f} {np.log10(Tq[qry[1]]/Tt[qry[1]]):+.2f} | NT/2 diff {chk:.1e} | D[{b['D_min']:.2f},{b['D_max']:.2f}] lamD {b['D_max']*lam:.1f} | {dt:.1f}s", flush=True)
