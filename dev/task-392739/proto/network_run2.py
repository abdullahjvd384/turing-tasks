import numpy as np, sys
import estimators_proto as E, spectral_proto as S
from network_proto import BondNetwork
L=20; zgrid=np.unique(np.concatenate([np.linspace(0,1,1501),np.geomspace(1e-9,1e-2,300)]))
for seed,pf in ((11,0.5),(12,0.45),(13,0.55),(14,0.5)):
    rng=np.random.default_rng(seed); net=BondNetwork((rng.random((2,L,L))<pf).astype(int)); E.Network=lambda pat,k,net=net: net
    for kappa,eps_r in ((1e4,3.0),):
        for wmin,noise in ((10.0,1e-4),(20.0,1e-4),(30.0,3e-5),(10.0,3e-4)):
            w=np.geomspace(wmin,wmin*1000,30); h=(kappa+1j*w*eps_r)/(1+1j*w); s=1/(1-h); s0=1/(1-kappa); T=net.A(kappa).real; line=[]
            for e,name in ((0,"xx"),(1,"yy")):
                Fo=np.array([1-net.A(x)[e,e] for x in h]); lo,hi=S.lp_bounds(s,Fo,3*noise*np.abs(1-Fo),s0,zgrid)
                line.append(f"{name} LP±{(hi-lo)/2/T[e,e]:.3f}")
            r=E.run(seed,1,pf,kappa,eps_r,wmin,noise)
            for name in ("xx","yy"):
                line.append(name+" "+" ".join(f"{k[:8]}={v:+.3f}" for k,v in r[name].items() if k not in("truth","lowest_freq_ReA")))
            print(f"seed={seed} p={pf} wmin={wmin:g} noise={noise:g} | "+" | ".join(line),flush=True)
