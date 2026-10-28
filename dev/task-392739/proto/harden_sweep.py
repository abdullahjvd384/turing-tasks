# Hardening sweep: which network families / windows make every positive-DRT variant fail while the LP certificate stays narrow?
import numpy as np, sys, json, time
from scipy.optimize import lsq_linear
from scipy.ndimage import gaussian_filter
from network_proto import BondNetwork
import spectral_proto as S
def family(name,L,rng,par):
    if name=="bond":                     # uncorrelated bond percolation, fraction par
        return (rng.random((2,L,L))<par).astype(int)
    if name=="islands":                  # thresholded Gaussian field (correlation length par[0]), conductor fraction par[1]
        f=gaussian_filter(rng.normal(size=(L,L)),par[0],mode="wrap"); t=np.quantile(f,1-par[1]); site=f>t
        hb=site&np.roll(site,-1,0); vb=site&np.roll(site,-1,1)   # bond is conductor if both end sites are conductor
        return np.stack([hb,vb]).astype(int)
def drt(w,Yn,noise,tlo,thi,ridge):
    tau=np.geomspace(tlo,thi,200); Kd=(1j*w[:,None]*tau[None])/(1+1j*w[:,None]*tau[None])
    Mc=np.hstack([np.ones((len(w),1)),1j*w[:,None],Kd]); wt=1/(noise*np.abs(Yn))
    M=np.vstack([Mc.real*wt[:,None],Mc.imag*wt[:,None]]); b=np.concatenate([Yn.real*wt,Yn.imag*wt])
    if ridge is None: return lsq_linear(M,b,bounds=(0,np.inf),method='bvls',max_iter=5000).x[0]
    D=np.zeros((len(tau)-2,len(tau)+2)); 
    for i in range(len(tau)-2): D[i,i+2:i+5]=[1,-2,1]
    best=None
    for lam in np.geomspace(1e-4,1e3,15):           # discrepancy principle: largest lam with chi2 <= 2 n
        x=lsq_linear(np.vstack([M,np.sqrt(lam)*D*np.abs(b).max()/10]),np.concatenate([b,np.zeros(D.shape[0])]),bounds=(0,np.inf),method='bvls',max_iter=5000).x
        chi2=np.sum((M@x-b)**2)
        if chi2<=2*len(b): best=x[0]
    return best if best is not None else np.nan
def stieltjes(s,An,noise,s0):
    z=np.unique(np.concatenate([np.linspace(0,1,301),np.geomspace(1e-9,1e-2,80)])); G=1/(s[:,None]-z[None]); Fo=1-An; wt=1/(noise*np.abs(An))
    M=np.vstack([G.real*wt[:,None],G.imag*wt[:,None]]); b=np.concatenate([Fo.real*wt,Fo.imag*wt])
    mu=lsq_linear(M,b,bounds=(0,np.inf),method='bvls',max_iter=5000).x; return 1-np.real(np.sum(mu/(s0-z)))
if __name__=="__main__":
    L=24; kappa=1e4; eps_r=3.0; nw=40; zg=np.unique(np.concatenate([np.linspace(0,1,1501),np.geomspace(1e-10,1e-2,300)]))
    configs=[("bond",0.5),("bond",0.47),("islands",(1.5,0.45)),("islands",(1.5,0.5)),("islands",(2.5,0.45)),("islands",(2.5,0.5))]
    for fam,par in configs:
        for seed in (1,2):
            rng=np.random.default_rng(seed); net=BondNetwork(family(fam,L,rng,par)); T=np.diag(net.A(kappa).real)
            for wmin,noise in ((10,1e-4),(30,1e-4),(30,3e-5),(100,3e-5)):
                w=np.geomspace(wmin,wmin*1000,nw); h=(kappa+1j*w*eps_r)/(1+1j*w); s=1/(1-h); s0=1/(1-kappa); nr=np.random.default_rng(99+seed)
                row=[]
                for e,name in ((0,"xx"),(1,"yy")):
                    A=np.array([net.A(x)[e,e] for x in h]); Y=A*(1+1j*w); Yn=Y+noise*np.abs(Y)*(nr.normal(size=nw)+1j*nr.normal(size=nw)); An=Yn/(1+1j*w)
                    lo,hi=S.lp_bounds(s,1-A,3*noise*np.abs(A),s0,zg)
                    errs=dict(LP=(hi-lo)/2/T[e],
                              drtW=(drt(w,Yn,noise,1e-3/w[-1],1e3/w[0],None)-T[e])/T[e],
                              drtWin=(drt(w,Yn,noise,1/w[-1],1/w[0],None)-T[e])/T[e],
                              drtR=(drt(w,Yn,noise,1e-3/w[-1],1e3/w[0],1)-T[e])/T[e],
                              stj=(stieltjes(s,An,noise,s0)-T[e])/T[e])
                    row.append(f"{name}(T={T[e]:.4g}) "+" ".join(f"{k}={v:+.3f}" for k,v in errs.items()))
                print(f"{fam}{par} seed={seed} wmin={wmin} noise={noise:g} | "+" | ".join(row),flush=True)
