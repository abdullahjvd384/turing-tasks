# Profile chi^2 over the unknown eps1 (Stieltjes NNLS at each value) and the target prediction along the profile.
import sys, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(ROOT/"tasks/task-392739/tests"),str(ROOT/"tasks/task-392739/solution"),str(ROOT/"dev/task-392739/proto")]
import generate_data as G
from unknown_eps2_test import chi2
for name in G.HIDDEN:
    spec=G.SPECS[name]; net=G.Network(G.bond_types(spec)); s1=1e-3; e1=5*G.EPS0; er=spec["eps_ratio"]
    om=np.geomspace(spec["wmin"],spec["wmin"]*1e3,G.N_FREQ)*s1/e1; g1=s1+1j*om*e1; k2=spec["target"]; s0=1/(1-k2)
    rng=np.random.default_rng(spec["seed"]+50_000); grid=np.linspace(0.90,1.10,41)
    for e in (0,1):
        g2=spec["contrast"]*s1+1j*om*er*e1; At=np.array([net.A(x)[e,e] for x in g2/g1]); Y=At*g1
        Yn=Y+G.NOISE*np.abs(Y)*(rng.normal(size=Y.size)+1j*rng.normal(size=Y.size)); T=net.A(k2)[e,e].real
        prof=[]
        for r in grid:
            g1c=s1+1j*om*r*e1; c,mu,z=chi2(1/(1-g2/g1c),Yn/g1c); prof.append((r,c,(1-np.sum(mu/(s0-z)))/T-1))
        prof=np.array(prof); cmin=prof[:,1].min(); ok=prof[prof[:,1]<=cmin+6.0]
        print(f"{name} {'xy'[e]*2}: chi2min={cmin:.1f} at eps1/true={prof[np.argmin(prof[:,1]),0]:.3f}; "
              f"dchi2<=6 region eps1/true=[{ok[:,0].min():.3f},{ok[:,0].max():.3f}] target err range=[{ok[:,2].min():+.4f},{ok[:,2].max():+.4f}]; "
              f"chi2 at 0.95/1.05: {np.interp(0.95,prof[:,0],prof[:,1])-cmin:.0f}/{np.interp(1.05,prof[:,0],prof[:,1])-cmin:.0f}",flush=True)
