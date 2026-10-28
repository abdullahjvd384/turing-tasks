# Feasibility probe: 2D periodic cell problem, cell-centred FV, harmonic face means.
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, time, sys
def aeff_xx(a):
    n=a.shape[0]; h=1.0/n; N=n*n; idx=np.arange(N).reshape(n,n)
    ax=2*a*np.roll(a,-1,0)/(a+np.roll(a,-1,0))   # face between i and i+1 (axis 0 = x)
    ay=2*a*np.roll(a,-1,1)/(a+np.roll(a,-1,1))
    r=[];c=[];v=[]
    for t,sh in ((ax,(-1,0)),(ay,(0,-1))):
        j=np.roll(idx,sh,(0,1)); tt=t.ravel()
        r+= [idx.ravel(),idx.ravel(),j.ravel(),j.ravel()]; c+=[idx.ravel(),j.ravel(),j.ravel(),idx.ravel()]; v+=[tt,-tt,tt,-tt]
    A=sp.csr_matrix((np.concatenate(v),(np.concatenate(r),np.concatenate(c))),shape=(N,N))
    # rhs for e_x: div(a e_x) discretised as flux differences -> b_i = (ax_{i-1/2}-ax_{i+1/2})*h  (scaled with h^2 dropped consistently)
    b=(ax-np.roll(ax,1,0)).ravel()*h
    A=A.tolil(); A[0,:]=0; A[0,0]=1; A=A.tocsr(); b[0]=0   # pin one value (zero-mean fixed after)
    chi=spl.spsolve(A.tocsc(),b).reshape(n,n)
    grad=(np.roll(chi,-1,0)-chi)/h
    return np.mean(ax*(1+grad))
for contrast in (1e2,1e4):
    print("contrast",contrast,"exact",np.sqrt(contrast))
    for n in (32,64,128,256,512):
        i=np.arange(n); a=np.where(((i[:,None]<n//2)^(i[None,:]<n//2)),contrast,1.0)
        t=time.time(); v=aeff_xx(a); print(f"  n={n:4d} aeff={v:.5f} relerr={(v-np.sqrt(contrast))/np.sqrt(contrast):+.4f} {time.time()-t:.1f}s",flush=True)
