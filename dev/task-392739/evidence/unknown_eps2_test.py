# Fix prototype: eps2 unknown (range stated). Certificate = union over feasible eps2 of the LP bounds at the target.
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
    grid=er*np.geomspace(0.5,2.0,41)
    for e in (0,1):
        h_true=(spec["contrast"]*s1+1j*om*er*e1)/g1
        At=np.array([net.A(x)[e,e] for x in h_true]); An=At+G.NOISE*np.abs(At)*(rng.normal(size=At.size)+1j*rng.normal(size=At.size))
        T=net.A(k2)[e,e].real; feas=[]; prof=[]
        for r in grid:
            s=1/(1-(spec["contrast"]*s1+1j*om*r*e1)/g1)
            b=lp(s,1-At,3*G.NOISE*np.abs(At),s0)
            if b: feas.append((r,b))
            c,mu,z=chi2(s,An); prof.append((c,r,1-np.sum(mu/(s0-z))))
        lo=min(b[0] for _,b in feas); hi=max(b[1] for _,b in feas); fr=[r for r,_ in feas]
        cbest,rbest,pred=min(prof)
        # generic: AAA in h with a guessed eps2 (the range midpoint in log scale, and +-20 %)
        out=[]
        for guess in (er*0.8,er*1.25,np.sqrt(1.5*6.0)):
            hg=(spec["contrast"]*s1+1j*om*guess*e1)/g1; out.append(f"aaa@{guess/er:.2f}x={aaa(hg,An,tol=3*G.NOISE)(k2)[0].real/T-1:+.3f}")
        print(f"{name} {'xy'[e]*2}: true eps_r={er} feasible eps_r=[{min(fr):.3f},{max(fr):.3f}] cert=[{lo/T-1:+.4f},{hi/T-1:+.4f}] "
              f"ref(eps_r={rbest:.3f}, chi2={cbest:.0f}) err={pred/T-1:+.4f} | "+" ".join(out),flush=True)
