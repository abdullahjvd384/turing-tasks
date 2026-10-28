# Fix prototype v2: eps1 unknown (range stated). Certificate = union over feasible eps2 of the LP bounds at the target.
import sys, numpy as np
from pathlib import Path
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(ROOT/"tasks/task-392739/tests"),str(ROOT/"tasks/task-392739/solution"),str(ROOT/"dev/task-392739/proto")]
import generate_data as G, predict as P
from estimators_proto import aaa
ZG=np.unique(np.concatenate([np.linspace(0,1,1201),np.geomspace(1e-10,1e-2,200),1-np.geomspace(1e-10,1e-2,200)]))
def lp(s,F,tol,s0):
    Gm=1/(s[:,None]-ZG[None]); g0=np.real(1/(s0-ZG))
    Aub=np.vstack([Gm.real,-Gm.real,Gm.imag,-Gm.imag,np.ones((1,ZG.size))]); bub=np.concatenate([F.real+tol,-(F.real-tol),F.imag+tol,-(F.imag-tol),[1.0]])
    a=linprog(g0,A_ub=Aub,b_ub=bub,bounds=(0,None),method="highs")
    if not a.success: return None
    b=linprog(-g0,A_ub=Aub,b_ub=bub,bounds=(0,None),method="highs"); return (1+b.fun, 1-a.fun)   # A range [1-Fmax, 1-Fmin]
def chi2(s,An):
    z=P.z_grid(); Gm=1/(s[:,None]-z[None]); wt=1/(G.NOISE*np.abs(An))
    M=np.vstack([Gm.real*wt[:,None],Gm.imag*wt[:,None]]); b=np.concatenate([(1-An).real*wt,(1-An).imag*wt])
    from scipy.optimize import lsq_linear
    r=lsq_linear(M,b,bounds=(0,np.inf),method="bvls",max_iter=20000); return 2*r.cost, r.x, z
for name in G.HIDDEN:
    spec=G.SPECS[name]; net=G.Network(G.bond_types(spec)); s1=1e-3; e1=5*G.EPS0; er=spec["eps_ratio"]
    om=np.geomspace(spec["wmin"],spec["wmin"]*1e3,G.N_FREQ)*s1/e1; g1=s1+1j*om*e1; k2=spec["target"]; s0=1/(1-k2)
    rng=np.random.default_rng(spec["seed"]+50_000)
    e1_true=e1; grid=np.geomspace(0.6,1.6,51)          # candidate eps1 / true eps1
    for e in (0,1):
        g2=spec["contrast"]*s1+1j*om*er*e1_true
        At=np.array([net.A(x)[e,e] for x in g2/g1]); Y=At*g1
        Yn=Y+G.NOISE*np.abs(Y)*(rng.normal(size=Y.size)+1j*rng.normal(size=Y.size))
        T=net.A(k2)[e,e].real; feas=[]; prof=[]
        for r in grid:
            g1c=s1+1j*om*r*e1_true; s=1/(1-g2/g1c); Ac=Y/g1c; Anc=Yn/g1c
            b=lp(s,1-Ac,3*G.NOISE*np.abs(Ac),s0)
            if b: feas.append((r,b))
            c,mu,z=chi2(s,Anc); prof.append((c,r,1-np.sum(mu/(s0-z))))
        lo=min(b[0] for _,b in feas) if feas else np.nan; hi=max(b[1] for _,b in feas) if feas else np.nan; fr=[r for r,_ in feas] or [np.nan]
        cbest,rbest,pred=min(prof)
        out=[]
        for guess in (0.8,0.9,1.0,1.1,1.25):
            g1c=s1+1j*om*guess*e1_true; out.append(f"aaa@{guess:.2f}={aaa(g2/g1c,Yn/g1c,tol=3*G.NOISE)(k2)[0].real/T-1:+.3f}")
        print(f"{name} {'xy'[e]*2}: feasible eps1/true=[{min(fr):.3f},{max(fr):.3f}] cert=[{lo/T-1:+.4f},{hi/T-1:+.4f}] "
              f"ref(eps1/true={rbest:.3f}) err={pred/T-1:+.4f} | "+" ".join(out),flush=True)
