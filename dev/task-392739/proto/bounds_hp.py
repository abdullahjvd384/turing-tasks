# Certified two-sided bounds, tensor-product Q_p (GLL Lagrange) on a geometrically graded periodic mesh.
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, time
from numpy.polynomial import legendre as Lg
def gll(p):
    if p==1: return np.array([-1.,1.])
    x=np.sort(np.real(Lg.legroots(Lg.legder([0]*p+[1])))); return np.concatenate([[-1],x,[1]])
def ref_mats(p):
    xn=gll(p); xq,wq=Lg.leggauss(p+3)
    V=np.vander(xn,p+1,increasing=True); C=np.linalg.inv(V)          # Lagrange coeffs
    Pq=np.vander(xq,p+1,increasing=True)@C                           # phi_k(xq)
    D=np.vander(xq,p,increasing=True)*np.arange(1,p+1)[None]; Dq=D@C[1:]  # phi_k'(xq)
    # on element of width h (ref [-1,1]): K = (2/h) * int phi'phi' , M = (h/2) int phi phi, G = int phi' = phi(1)-phi(-1)
    K=(Dq*wq[:,None]).T@Dq; M=(Pq*wq[:,None]).T@Pq; G=Dq.T@wq
    return K,M,G   # stiffness(ref), mass(ref), integral of derivative (ref, = per unit of d/dx in x)
def widths_1d(n,L,q,nb):
    s=1.0/n; d=(s/2)*q**np.arange(L+1)
    inner=[d[-1]]+list(d[:-1][::-1]-d[1:][::-1])                    # graded part near the line
    # split the outermost (largest) graded element into nb equal bulk elements
    big=inner[-1]; half=inner[:-1]+[big/nb]*nb
    seg=np.array(half+half[::-1]); return np.tile(seg,n), np.repeat(np.arange(n),seg.size)
def a_eff_primal(a,p,L,q,nb):
    n=a.shape[0]; w,pix=widths_1d(n,L,q,nb); m=w.size; Mg=m*p
    K1,M1,G1=ref_mats(p)
    I,J=np.meshgrid(np.arange(m),np.arange(m),indexing='ij'); I=I.ravel(); J=J.ravel()
    hx=w[I]; hy=w[J]; c=a[pix[I],pix[J]]
    # local index = ix*(p+1)+iy  -> kron(X,Y)
    Kx=np.kron(K1,M1); Ky=np.kron(M1,K1)   # d/dx term: stiffness in x, mass in y
    Ke=c[:,None,None]*((hy/hx)[:,None,None]*Kx[None]+(hx/hy)[:,None,None]*Ky[None])
    ones_int=M1.sum(1)                      # int phi over ref element
    gx=np.kron(G1,ones_int); gy=np.kron(ones_int,G1)   # int dphi/dx dx dy = (hy/2)*gx ; similarly
    fx=-(c*hy/2)[:,None]*gx[None]; fy=-(c*hx/2)[:,None]*gy[None]
    lx=np.arange(p+1)
    gxi=(I[:,None]*p+lx[None])%Mg; gyi=(J[:,None]*p+lx[None])%Mg
    nodes=(gxi[:,:,None]*Mg+gyi[:,None,:]).reshape(len(I),-1)
    N=Mg*Mg; nl=(p+1)**2
    K=sp.csr_matrix((Ke.ravel(),(np.repeat(nodes,nl,1).ravel(),np.tile(nodes,(1,nl)).ravel())),shape=(N,N))
    F=np.zeros((N,2)); np.add.at(F[:,0],nodes.ravel(),fx.ravel()); np.add.at(F[:,1],nodes.ravel(),fy.ravel())
    # pin a bulk node (mid-pixel), symmetric diagonal scaling
    pin=(np.argmax(w)*p+p//2)*Mg+(np.argmax(w)*p+p//2)
    keep=np.setdiff1d(np.arange(N),[pin]); Kr=K[keep][:,keep].tocsc()
    dg=1/np.sqrt(Kr.diagonal()); S=sp.diags(dg)
    lu=spl.splu((S@Kr@S).tocsc())
    X=np.zeros((N,2)); X[keep]=dg[:,None]*lu.solve(dg[:,None]*F[keep])
    A=(c*hx*hy).sum()*np.eye(2)-F.T@X
    return 0.5*(A+A.T),N
R=np.array([[0,-1],[1,0.]])
def bracket(a,p,L,q,nb):
    U,N=a_eff_primal(a,p,L,q,nb); B,_=a_eff_primal(1.0/a,p,L,q,nb)
    return U,np.linalg.inv(R@B@R.T),N
if __name__=="__main__":
    cases=[("chk",np.array([[1,10.],[10,1]]),np.sqrt(10)),("chk",np.array([[1,100.],[100,1]]),10.0),
           ("chk",np.array([[1,1e4],[1e4,1]]),100.0),("sq25",np.array([[100.,1],[1,1]]),np.sqrt(301/103))]
    for name,a,ex in cases:
        for p,L,q,nb in ((4,12,0.2,3),(6,20,0.2,3),(6,30,0.15,3)):
            t=time.time()
            try:
                U,Lo,N=bracket(a,p,L,q,nb)
                print(f"{name} k={a.max():g} p={p} L={L} q={q} N={N}: U={U[0,0]:.7f} L={Lo[0,0]:.7f} ex={ex:.7f} relgap={(U[0,0]-Lo[0,0])/ex:.2e} Uerr={(U[0,0]-ex)/ex:+.2e} Lerr={(Lo[0,0]-ex)/ex:+.2e} {time.time()-t:.1f}s",flush=True)
            except Exception as e: print(name,p,L,"ERR",e)
