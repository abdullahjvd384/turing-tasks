# Cross-property target: data at contrast kappa (window), predict DC conductivity at another contrast kappa2.
import numpy as np
from scipy.optimize import least_squares
from network_proto import BondNetwork
from harden_sweep import family, stieltjes
import spectral_proto as S
L=24; kappa=1e4; eps_r=3.0; nw=40; zg=np.unique(np.concatenate([np.linspace(0,1,1501),np.geomspace(1e-10,1e-2,300)]))
def mg(p,hh): f,Ld=p; return 1+f*(hh-1)/(1+(1-f)*Ld*(hh-1))
def brug(p,hh):
    f,Ld=p; P=np.polynomial.polynomial; out=[]
    for x in np.atleast_1d(hh):
        co=P.polyadd(P.polymul([1-f,-(1-f)],[Ld*x,1-Ld]),P.polymul([f*x,-f],[Ld,1-Ld])); r=np.roots(co[::-1])
        out.append(r[np.argmin(np.abs(r-(1+f*(x-1))))] if np.iscomplexobj(x) else r[np.argmax(r.real)])
    return np.array(out)
for fam,par in (("bond",0.5),("bond",0.47),("islands",(1.5,0.45)),("islands",(2.5,0.5))):
    for seed in (1,2):
        net=BondNetwork(family(fam,L,np.random.default_rng(seed),par))
        for wmin,noise in ((10,1e-4),(30,1e-4)):
            w=np.geomspace(wmin,wmin*1000,nw); h=(kappa+1j*w*eps_r)/(1+1j*w); s=1/(1-h); nr=np.random.default_rng(7+seed); row=[]
            for e,name in ((0,"xx"),(1,"yy")):
                A=np.array([net.A(x)[e,e] for x in h]); An=A+noise*np.abs(A)*(nr.normal(size=nw)+1j*nr.normal(size=nw))
                for k2 in (1e2,1e3):
                    s2=1/(1-k2); T=net.A(k2).real[e,e]; lo,hi=S.lp_bounds(s,1-A,3*noise*np.abs(A),s2,zg)
                    rm=least_squares(lambda p:np.concatenate([(mg(p,h)-An).real,(mg(p,h)-An).imag])/np.tile(np.abs(An),2),[0.5,0.5],bounds=([0,0],[1,1]))
                    rb=least_squares(lambda p:np.concatenate([(brug(p,h)-An).real,(brug(p,h)-An).imag])/np.tile(np.abs(An),2),[0.5,0.5],bounds=([0.01,0.01],[0.99,0.99]))
                    row.append(f"{name}@{k2:g}: LP±{(hi-lo)/2/T:.3f} stj={(stieltjes(s,An,noise,s2)-T)/T:+.3f} MG={(mg(rm.x,k2)-T)/T:+.2f} BR={(brug(rb.x,k2)[0].real-T)/T:+.2f}")
            print(f"{fam}{par} seed={seed} wmin={wmin} | "+" | ".join(row),flush=True)
