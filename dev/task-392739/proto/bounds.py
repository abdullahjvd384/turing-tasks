# Certified two-sided bounds on A_eff for pixel (checkerboard-type) microstructures.
# Upper: primal Q1 FEM on a geometrically graded tensor mesh (Loewner upper bound).
# Lower: same on 1/a, mapped through 2D duality A*(a) = (R A*(1/a) R^T)^{-1}.
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, sys, time
def widths_1d(n, L, q):
    s=1.0/n; d=(s/2)*q**np.arange(L+1)            # distances from the line: s/2, s/2 q, ..., s/2 q^L
    half=np.concatenate([[d[-1]], d[:-1][::-1]-d[1:][::-1]])  # from line outward: innermost width d_L, then d_{j}-d_{j+1}
    seg=np.concatenate([half, half[::-1]])        # graded to both ends of the segment
    return np.tile(seg,n), np.repeat(np.arange(n), seg.size)  # widths, pixel index of each element
def a_eff_primal(a, L, q):
    n=a.shape[0]; wx,px=widths_1d(n,L,q); m=wx.size; wy,py=wx,px
    K1=np.array([[1,-1],[-1,1.]]); M1=np.array([[2,1],[1,2.]])/6; G1=np.array([-0.5,0.5])  # int phi' = [-1,1], int phi = [h/2,h/2]
    I,J=np.meshgrid(np.arange(m),np.arange(m),indexing='ij'); I=I.ravel(); J=J.ravel()
    hx=wx[I]; hy=wy[J]; c=a[px[I],py[J]]
    # local node order (i,j),(i+1,j),(i,j+1),(i+1,j+1): index = ix + 2*iy
    Kx=np.kron(M1,K1); Ky=np.kron(K1,M1)   # kron(Y,X) ordering -> idx = ix + 2*iy
    Ke=c[:,None,None]*((hy/hx)[:,None,None]*Kx[None]+(hx/hy)[:,None,None]*Ky[None])
    gx=np.kron([0.5,0.5],G1*2)  # int dphi/dx over elem = hy * (+-1/2) : kron(y-mass-integral/h, x-deriv-integral)
    gy=np.kron(G1*2,[0.5,0.5])
    fx_e=-(c*hy)[:,None]*gx[None]; fy_e=-(c*hx)[:,None]*gy[None]
    nid=lambda i,j:(i%m)*m+(j%m)
    nodes=np.stack([nid(I,J),nid(I+1,J),nid(I,J+1),nid(I+1,J+1)],1)
    N=m*m
    K=sp.csr_matrix((Ke.ravel(),(np.repeat(nodes,4,1).ravel(),np.tile(nodes,(1,4)).ravel())),shape=(N,N))
    F=np.zeros((N,2)); np.add.at(F[:,0],nodes.ravel(),fx_e.ravel()); np.add.at(F[:,1],nodes.ravel(),fy_e.ravel())
    keep=np.arange(1,N); Kr=K[keep][:,keep].tocsc()
    X=np.zeros((N,2)); lu=spl.splu(Kr); X[keep]=lu.solve(F[keep])
    area=(hx*hy); mean_c=(c*area).sum()
    A=mean_c*np.eye(2)-F.T@X
    return 0.5*(A+A.T), N
R=np.array([[0,-1],[1,0.]])
def bracket(a,L,q):
    U,N=a_eff_primal(a,L,q); B,_=a_eff_primal(1.0/a,L,q)
    Lo=np.linalg.inv(R@B@R.T); return U,Lo,N
if __name__=="__main__":
    for kappa in (10.0,100.0):
        a=np.array([[1,kappa],[kappa,1.]])
        for L,q in ((10,0.3),(20,0.3),(30,0.3)):
            t=time.time(); U,Lo,N=bracket(a,L,q)
            print(f"chk kappa={kappa:g} L={L} q={q} N={N}: upper={U[0,0]:.6f} lower={Lo[0,0]:.6f} exact={np.sqrt(kappa):.6f} gap={(U[0,0]-Lo[0,0])/np.sqrt(kappa):.2e} {time.time()-t:.1f}s",flush=True)
    # square array of squares p=0.25: 2x2 pixels, one high pixel -> s1*sqrt((s1+3s2)/(3s1+s2))
    for kappa in (10.0,100.0):
        a=np.array([[kappa,1],[1,1.]]); ex=np.sqrt((1+3*kappa)/(3+kappa))
        for L,q in ((20,0.3),):
            U,Lo,N=bracket(a,L,q); print(f"sq p=.25 kappa={kappa:g}: upper={U[0,0]:.6f} lower={Lo[0,0]:.6f} exact={ex:.6f} offdiag={U[0,1]:.1e}",flush=True)
