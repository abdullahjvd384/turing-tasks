# Two-phase periodic bond network (square lattice L x L): exact Stieltjes function of the contrast h.
import numpy as np, scipy.linalg as sla, sys
import estimators_proto as E, spectral_proto as S
class BondNetwork:
    def __init__(self,types):           # types: (2,L,L) array, [0]=horizontal bond (i,j)-(i+1,j), [1]=vertical (i,j)-(i,j+1); 1 = phase 2
        L=types.shape[1]; N=L*L; nid=lambda i,j:(i%L)*L+(j%L)
        I,J=np.meshgrid(np.arange(L),np.arange(L),indexing='ij'); I=I.ravel(); J=J.ravel()
        K=[np.zeros((N,N)),np.zeros((N,N))]; F=[np.zeros((N,2)),np.zeros((N,2))]; c=[np.zeros(2),np.zeros(2)]
        for d,(di,dj) in enumerate(((1,0),(0,1))):
            a=nid(I,J); b=nid(I+di,J+dj); t=types[d].ravel(); e=np.array([di,dj],float)
            for q in (0,1):
                s=t==q; aa=a[s]; bb=b[s]
                np.add.at(K[q],(aa,aa),1); np.add.at(K[q],(bb,bb),1); np.add.at(K[q],(aa,bb),-1); np.add.at(K[q],(bb,aa),-1)
                # energy g (u_b - u_a + e.d)^2 ; linear term 2 g (e.d)(u_b-u_a) -> F = -g (e.d) (delta_b - delta_a)
                for k in (0,1):
                    np.add.at(F[q][:,k],bb,-e[k]); np.add.at(F[q][:,k],aa,e[k])
                c[q]+=s.sum()*e**2
        keep=np.arange(1,N); K1=K[0][np.ix_(keep,keep)]; K2=K[1][np.ix_(keep,keep)]
        self.c=[np.diag(c[0])/N,np.diag(c[1])/N]; self.N=N
        lam,V=sla.eigh(K2,K1+K2+1e-14*np.eye(N-1)); self.lam=np.clip(lam,0,1)
        self.P1=V.T@F[0][keep]; self.P2=V.T@F[1][keep]
    def A(self,h):
        d=1+(h-1)*self.lam; P=self.P1+h*self.P2
        return self.c[0]+h*self.c[1]-((P.T*(1/d))@P)/self.N
if __name__=="__main__":
    L=int(sys.argv[1]) if len(sys.argv)>1 else 20
    zgrid=np.unique(np.concatenate([np.linspace(0,1,1501),np.geomspace(1e-9,1e-2,300)]))
    for seed,pf in ((11,0.5),(12,0.45),(13,0.55)):
        rng=np.random.default_rng(seed); types=(rng.random((2,L,L))<pf).astype(int); net=BondNetwork(types)
        E.Network=lambda pat,k,net=net: net    # plug into the estimator harness
        for kappa,eps_r in ((1e4,3.0),(1e2,3.0)):
            for wmin in (1.0,10.0,100.0):
                for noise in (1e-4,1e-3):
                    w=np.geomspace(wmin,wmin*1000,30); h=(kappa+1j*w*eps_r)/(1+1j*w); s=1/(1-h); s0=1/(1-kappa)
                    T=net.A(kappa).real; line=[]
                    for e,name in ((0,"xx"),(1,"yy")):
                        Fo=np.array([1-net.A(x)[e,e] for x in h]); lo,hi=S.lp_bounds(s,Fo,3*noise*np.abs(1-Fo),s0,zgrid)
                        line.append(f"{name}: truth={T[e,e]:.4g} LPhalf={(hi-lo)/2/T[e,e]:.3f}")
                    r=E.run(seed,1,pf,kappa,eps_r,wmin,noise)
                    for name in ("xx","yy"):
                        line.append(name+" "+" ".join(f"{k[:6]}={v:+.3f}" for k,v in r[name].items() if k not in("truth","lowest_freq_ReA")))
                    print(f"seed={seed} p={pf} kappa={kappa:g} wmin={wmin:g} noise={noise:g} | "+" | ".join(line),flush=True)
