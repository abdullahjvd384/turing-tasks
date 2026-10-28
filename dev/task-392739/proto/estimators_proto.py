# Shortcut estimators vs the Stieltjes-constrained fit, on Q1-network "composites" (prototype only).
import numpy as np, sys, warnings
from scipy.optimize import least_squares, lsq_linear
from spectral_proto import Network
warnings.filterwarnings("ignore")
def aaa(Z,F,tol=1e-13,mmax=40):
    J=list(range(len(Z))); zj=[]; fj=[]; R=np.mean(F)*np.ones_like(F)
    for _ in range(min(mmax,len(Z)//2)):
        j=int(np.argmax(np.abs(F-R)*np.isin(np.arange(len(Z)),J))); zj.append(Z[j]); fj.append(F[j]); J.remove(j)
        C=1/(Z[J][:,None]-np.array(zj)[None]); A=(F[J][:,None]-np.array(fj)[None])*C
        _,_,Vh=np.linalg.svd(A,full_matrices=False); w=Vh[-1].conj()
        N=C@(w*np.array(fj)); D=C@w; R=F.copy(); R[J]=N/D
        if np.max(np.abs(F-R))<=tol*np.max(np.abs(F)): break
    zj=np.array(zj); fj=np.array(fj)
    def r(z):
        z=np.atleast_1d(z).astype(complex); CC=1/(z[:,None]-zj[None]); out=(CC@(w*fj))/(CC@w)
        hit=np.isclose(z[:,None],zj[None]); 
        for i,k in zip(*np.nonzero(hit)): out[i]=fj[k]
        return out
    return r
def run(seed,n,pfrac,kappa,eps_r,wmin,noise,k=8,nw=30):
    rng=np.random.default_rng(seed); pat=(rng.random((n,n))<pfrac).astype(int)
    net=Network(pat,k); truth=np.diag(net.A(kappa).real)
    w=np.geomspace(wmin,wmin*1000,nw); h=(kappa+1j*w*eps_r)/(1+1j*w); s=1/(1-h)
    nrng=np.random.default_rng(1000+seed); res={}
    for e,name in ((0,"xx"),(1,"yy")):
        A=np.array([net.A(x)[e,e] for x in h]); Y=A*(1+1j*w)                   # measured admittivity / sigma1
        Yn=Y+noise*np.abs(Y)*(nrng.normal(size=nw)+1j*nrng.normal(size=nw))
        An=Yn/(1+1j*w); T=truth[e]; out={}
        out["lowest_freq_ReA"]=An[0].real
        # Cole-Cole in admittivity: Y = Yinf + (Y0-Yinf)/(1+(iwt)^a) + i w einf
        def cc(p,ww): Y0,Yi,lt,a,ei=p; return Yi+(Y0-Yi)/(1+(1j*ww*np.exp(lt))**a)+1j*ww*ei
        best=None
        for lt0 in np.linspace(-3,3,7):
            p0=[abs(An[0].real),abs(Yn[-1].real),lt0,0.8,(Yn[-1].imag/w[-1])]
            r=least_squares(lambda p:np.concatenate([(cc(p,w)-Yn).real,(cc(p,w)-Yn).imag])/np.tile(np.abs(Yn),2),p0,bounds=([0,0,-10,0.05,-np.inf],[np.inf,np.inf,10,1,np.inf]))
            if best is None or r.cost<best.cost: best=r
        out["cole_cole"]=best.x[0]
        # Havriliak-Negami: Y = Yinf + (Y0-Yinf)/(1+(iwt)^a)^b + i w einf
        def hn(p,ww): Y0,Yi,lt,a,b,ei=p; return Yi+(Y0-Yi)/(1+(1j*ww*np.exp(lt))**a)**b+1j*ww*ei
        best=None
        for lt0 in np.linspace(-3,3,7):
            p0=[abs(An[0].real),abs(Yn[-1].real),lt0,0.8,0.8,(Yn[-1].imag/w[-1])]
            r=least_squares(lambda p:np.concatenate([(hn(p,w)-Yn).real,(hn(p,w)-Yn).imag])/np.tile(np.abs(Yn),2),p0,bounds=([0,0,-10,0.05,0.05,-np.inf],[np.inf,np.inf,10,1,1,np.inf]))
            if best is None or r.cost<best.cost: best=r
        out["havriliak_negami"]=best.x[0]
        # Maxwell-Garnett (ellipsoidal, depolarisation L) and Bruggeman: fit p, L to A(h)
        def mg(p,hh): f,L=p; return 1+f*(hh-1)/(1+(1-f)*L*(hh-1))
        r=least_squares(lambda p:np.concatenate([(mg(p,h)-An).real,(mg(p,h)-An).imag])/np.tile(np.abs(An),2),[0.5,0.5],bounds=([0,0],[1,1]))
        out["maxwell_garnett"]=mg(r.x,kappa).real
        def brug(p,hh):
            f,L=p; # anisotropic Bruggeman: (1-f)(1-A)/(A+L(1-A)) + f(hh-A)/(A+L(hh-A)) = 0 -> quadratic in A
            a2=-L*(1-f)*1 + 0  # solve numerically per point
            out_=[]
            for x in np.atleast_1d(hh):
                c2=L; c1=(1-L)-L*((1-f)+f*x)+ (L*0); 
                # derive: (1-f)(1-A)(A+L(x-A)) + f(x-A)(A+L(1-A)) = 0
                P=np.polynomial.polynomial
                t1=P.polymul([1-f,-(1-f)],[L*x,1-L]); t2=P.polymul([f*x,-f],[L,1-L]); co=P.polyadd(t1,t2)
                rts=np.roots(co[::-1]); rts=rts[np.argmax(rts.real)] if np.all(np.isreal(x)) else rts[np.argmax(rts.real+rts.imag*np.sign(np.imag(x)))]
                out_.append(rts)
            return np.array(out_)
        r=least_squares(lambda p:np.concatenate([(brug(p,h)-An).real,(brug(p,h)-An).imag])/np.tile(np.abs(An),2),[0.5,0.5],bounds=([0.01,0.01],[0.99,0.99]))
        out["bruggeman"]=brug(r.x,kappa)[0].real
        # unconstrained rational (AAA) in h, evaluated at kappa
        try: out["aaa_rational"]=aaa(h,An,tol=3*noise)(kappa)[0].real
        except Exception: out["aaa_rational"]=np.nan
        # positive DRT (RC Foster admittance): Y = k0 + kinf*iw + sum k_j iw t_j/(1+iw t_j), k >= 0 ; DC = k0
        for lab,(tlo,thi) in (("drt_wide",(1e-3/w[-1],1e3/w[0])),("drt_window",(1/w[-1],1/w[0]))):
            tau=np.geomspace(tlo,thi,240); Kd=(1j*w[:,None]*tau[None])/(1+1j*w[:,None]*tau[None])
            Mc=np.hstack([np.ones((nw,1)),1j*w[:,None],Kd]); wt2=1/(noise*np.abs(Yn))
            M2=np.vstack([Mc.real*wt2[:,None],Mc.imag*wt2[:,None]]); b2=np.concatenate([Yn.real*wt2,Yn.imag*wt2])
            kk=lsq_linear(M2,b2,bounds=(0,np.inf),method='bvls',max_iter=5000).x; out[lab]=kk[0]
        # Stieltjes-constrained NNLS: F(s) = sum mu_j/(s - z_j), mu >= 0
        z=np.unique(np.concatenate([np.linspace(0,1,301),np.geomspace(1e-6,1e-2,60)]))
        G=1/(s[:,None]-z[None]); Fo=1-An; wt=1/(noise*np.abs(An))
        M=np.vstack([(G.real*wt[:,None]),(G.imag*wt[:,None])]); b=np.concatenate([Fo.real*wt,Fo.imag*wt])
        mu=lsq_linear(M,b,bounds=(0,np.inf),method='bvls',max_iter=5000).x; out["stieltjes_nnls"]=1-np.real(np.sum(mu/(1/(1-kappa)-z)))
        res[name]={kk:(v-T)/T for kk,v in out.items()}; res[name]["truth"]=T
    return res
if __name__=="__main__":
    for seed,n,pf in ((1,4,0.5),(7,4,0.375),(3,6,0.45)):
        for wmin,noise in ((1.0,1e-4),(3.0,1e-4),(1.0,3e-4)):
            r=run(seed,n,pf,100.0,4.0,wmin,noise)
            for d in ("xx","yy"):
                print(f"seed={seed} n={n} wmin={wmin} noise={noise} {d} truth={r[d]['truth']:.3f} "+" ".join(f"{k}={v:+.3f}" for k,v in r[d].items() if k!="truth"),flush=True)
