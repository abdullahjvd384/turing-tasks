# Identifiability prototype for inverse homogenization (impedance spectroscopy -> DC conductivity).
# "Composite" = Q1 FEM network of a pixel pattern (a genuine Stieltjes function of the contrast h).
# Data: effective admittivity at frequencies w >= w_min, h(w) = (kappa + i w eps_r)/(1 + i w); target: h = kappa (DC).
import numpy as np, scipy.linalg as sla, scipy.sparse as sp, sys, json, time
from scipy.optimize import linprog
def q1_split(pat,k):
    # assemble K1 (phase-1 elements), K2 (phase-2 elements), and loads f1,f2 for e_x and e_y
    n=pat.shape[0]; m=n*k; h=1.0/m
    I,J=np.meshgrid(np.arange(m),np.arange(m),indexing='ij'); I=I.ravel(); J=J.ravel()
    ph=pat[I//k,J//k]
    Kref=np.array([[4,-1,-1,-2],[-1,4,-2,-1],[-1,-2,4,-1],[-2,-1,-1,4]])/6.0  # nodes (i,j),(i+1,j),(i,j+1),(i+1,j+1)
    gx=np.array([-1,1,-1,1])*h/2; gy=np.array([-1,-1,1,1])*h/2
    nid=lambda i,j:(i%m)*m+(j%m); nodes=np.stack([nid(I,J),nid(I+1,J),nid(I,J+1),nid(I+1,J+1)],1); N=m*m
    out={}
    for q in (0,1):
        sel=ph==q; nd=nodes[sel]
        K=sp.csr_matrix((np.tile(Kref.ravel(),sel.sum()),(np.repeat(nd,4,1).ravel(),np.tile(nd,(1,4)).ravel())),shape=(N,N)).toarray()
        F=np.zeros((N,2)); np.add.at(F[:,0],nd.ravel(),-np.tile(gx,sel.sum())); np.add.at(F[:,1],nd.ravel(),-np.tile(gy,sel.sum()))
        out[q]=(K,F,sel.mean())
    return out
class Network:
    def __init__(self,pat,k):
        d=q1_split(pat,k); K1,F1,v1=d[0]; K2,F2,v2=d[1]; self.v=(v1,v2)
        keep=np.arange(1,K1.shape[0])
        K1=K1[np.ix_(keep,keep)]; K2=K2[np.ix_(keep,keep)]; self.F1=F1[keep]; self.F2=F2[keep]
        lam,V=sla.eigh(K2,K1+K2); self.lam=np.clip(lam,0,1); self.V=V   # V^T (K1+K2) V = I
        self.P1=V.T@self.F1; self.P2=V.T@self.F2
    def A(self,h):   # effective tensor / sigma1 for contrast h (complex ok)
        d=1+(h-1)*self.lam; P=self.P1+h*self.P2
        return (self.v[0]+h*self.v[1])*np.eye(2)-(P.T*(1/d))@P
def F_of(A_e): return 1-A_e          # Bergman F(s) = 1 - sigma*_ee/sigma1, s = 1/(1-h)
def lp_bounds(s_obs,F_obs,tol,s0,zgrid):
    # variables mu_j >= 0 on zgrid; |Re,Im(sum mu_j/(s_i - z_j) - F_obs_i)| <= tol_i; total mass <= 1
    G=1.0/(s_obs[:,None]-zgrid[None,:]); g0=np.real(1.0/(s0-zgrid))
    Aub=np.vstack([G.real,-G.real,G.imag,-G.imag,np.ones((1,zgrid.size))])
    bub=np.concatenate([F_obs.real+tol,-(F_obs.real-tol),F_obs.imag+tol,-(F_obs.imag-tol),[1.0]])
    lo=linprog(g0,A_ub=Aub,b_ub=bub,bounds=(0,None),method="highs"); hi=linprog(-g0,A_ub=Aub,b_ub=bub,bounds=(0,None),method="highs")
    return (lo.fun if lo.success else np.nan),(-hi.fun if hi.success else np.nan)
if __name__=="__main__":
    seed=int(sys.argv[1]); n=int(sys.argv[2]); pfrac=float(sys.argv[3]); k=int(sys.argv[4])
    rng=np.random.default_rng(seed); pat=(rng.random((n,n))<pfrac).astype(int)
    t=time.time(); net=Network(pat,k); print("pattern",pat.tolist(),"eig",f"{time.time()-t:.0f}s",flush=True)
    zgrid=np.concatenate([np.linspace(0,1,1501),np.geomspace(1e-7,1e-2,200)]); zgrid=np.unique(zgrid)
    for kappa,eps_r in ((100.0,4.0),(30.0,4.0)):
        s0=1/(1-kappa); Ttrue=net.A(kappa).real
        for wmin in (0.3,1.0,3.0,10.0):
            w=np.geomspace(wmin,wmin*1000,30); h=(kappa+1j*w*eps_r)/(1+1j*w); s=1/(1-h)
            for noise in (1e-4,1e-3):
                for e,name in ((0,"xx"),(1,"yy")):
                    Fo=np.array([F_of(net.A(hh)[e,e]) for hh in h]); tol=3*noise*np.abs(1-Fo)
                    lo,hi=lp_bounds(s,Fo,tol,s0,zgrid)   # bounds on F(s0) -> sigma = 1 - F
                    T=Ttrue[e,e]; slo,shi=1-hi,1-lo
                    print(f"kappa={kappa:g} wmin={wmin:g} noise={noise:g} {name}: truth={T:.4f} bounds=[{slo:.4f},{shi:.4f}] rel_halfwidth={(shi-slo)/2/T:.4f} |h(wmin)|={abs(h[0]):.1f}",flush=True)
