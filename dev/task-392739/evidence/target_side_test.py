# Which target contrasts keep the LP certificate narrow while a free rational fit (AAA) fails?
import sys, json, tempfile, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(ROOT/"tasks/task-392739/tests"),str(ROOT/"tasks/task-392739/solution"),str(ROOT/"dev/task-392739/proto")]
import generate_data as G, predict as P
from estimators_proto import aaa
from validate_specs import lp_halfwidth
for name in ("hidden_1","hidden_2","hidden_3","hidden_4","hidden_5"):
    spec=G.SPECS[name]; net=G.Network(G.bond_types(spec)); s1=1e-3; e1=5*G.EPS0
    om=np.geomspace(spec["wmin"],spec["wmin"]*1e3,G.N_FREQ)*s1/e1; g1=s1+1j*om*e1; g2=spec["contrast"]*s1+1j*om*spec["eps_ratio"]*e1
    h=g2/g1; s=1/(1-h); rng=np.random.default_rng(5); z=P.z_grid()
    for e in (0,1):
        At=np.array([net.A(x)[e,e] for x in h]); An=At+G.NOISE*np.abs(At)*(rng.normal(size=At.size)+1j*rng.normal(size=At.size))
        mu=P.fit_measure(s,An,z); r=aaa(h,An,tol=3*G.NOISE); row=[]
        for k2 in (0.03,0.1,0.3,1000.0,3*spec["contrast"]):
            s0=1/(1-k2); T=net.A(k2)[e,e].real; up,lo=lp_halfwidth(s,At,s0)
            row.append(f"k'={k2:g}: LP±{abs(up-lo)/2/T:.3f} stj={(1-np.sum(mu/(s0-z)))/T-1:+.3f} aaa={r(k2)[0].real/T-1:+.3f}")
        print(name,"xy"[e]*2," | ".join(row),flush=True)
