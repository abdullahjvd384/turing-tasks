# Periodic bilinear Q1 FEM (primal => upper bound on e.A_eff.e) for the 2D cell problem.
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, time
# reference element stiffness for unit square, bilinear: K = [[4,-1,-2,-1],...]/6 ; load from e_x term
Kref=np.array([[4,-1,-2,-1],[-1,4,-1,-2],[-2,-1,4,-1],[-1,-2,-1,4]])/6.0
# local nodes (0,0),(1,0),(1,1),(0,1); integral of dphi/dx over element (h-scaled): 
gx=np.array([-1,1,1,-1])/2.0   # * h  (int dphi/dx dx dy = h/2 * sign)
def aeff_xx(a):
    n=a.shape[0]; h=1.0/n; nid=lambda i,j:(i%n)*n+(j%n)
    I,J=np.meshgrid(np.arange(n),np.arange(n),indexing='ij'); I=I.ravel(); J=J.ravel(); av=a.ravel()
    nodes=np.stack([nid(I,J),nid(I+1,J),nid(I+1,J+1),nid(I,J+1)],1)
    rows=np.repeat(nodes,4,1).ravel(); cols=np.tile(nodes,(1,4)).ravel()
    vals=(av[:,None,None]*Kref[None]).ravel()
    K=sp.csr_matrix((vals,(rows,cols)),shape=(n*n,n*n))
    f=np.zeros(n*n); np.add.at(f,nodes.ravel(),-(av[:,None]*gx[None]*h).ravel())
    K=K.tolil(); K[0,:]=0; K[:,0]=0; K[0,0]=1; f[0]=0
    chi=spl.spsolve(K.tocsr(),f)
    # energy: aeff = <a(1+dchi/dx)^2 + a(dchi/dy)^2> = 1*<a> + f-term... use a_eff = <a> + <a dchi/dx> (Galerkin identity)
    return av.mean() - f@chi
for contrast in (1e2,1e4):
    print("contrast",contrast,"exact",np.sqrt(contrast))
    for n in (32,64,128,256,512):
        i=np.arange(n); a=np.where(((i[:,None]<n//2)^(i[None,:]<n//2)),contrast,1.0)
        t=time.time(); v=aeff_xx(a); print(f"  n={n:4d} aeff={v:.4f} relerr={(v-np.sqrt(contrast))/np.sqrt(contrast):+.4f} {time.time()-t:.1f}s",flush=True)
