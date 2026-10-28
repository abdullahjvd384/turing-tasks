# Complex contrast: uniform Q1 primal, uniform Q1 "dual" (primal on 1/a via 2D duality), graded hp, vs exact formulas.
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, time
import bounds_hp as B
def solve_complex(Kr,F):
    return spl.splu(Kr.tocsc()).solve(F)
def a_eff(a,p,widths):
    # copy of B.a_eff_primal for complex coefficients, no diagonal scaling (complex symmetric)
    n=a.shape[0]; w,pix=widths; m=w.size; Mg=m*p
    K1,M1,G1=B.ref_mats(p)
    I,J=np.meshgrid(np.arange(m),np.arange(m),indexing='ij'); I=I.ravel(); J=J.ravel()
    hx=w[I]; hy=w[J]; c=a[pix[I],pix[J]]
    Kx=np.kron(K1,M1); Ky=np.kron(M1,K1)
    Ke=c[:,None,None]*((hy/hx)[:,None,None]*Kx[None]+(hx/hy)[:,None,None]*Ky[None])
    oi=M1.sum(1); gx=np.kron(G1,oi); gy=np.kron(oi,G1)
    fx=-(c*hy/2)[:,None]*gx[None]; fy=-(c*hx/2)[:,None]*gy[None]
    lx=np.arange(p+1); gxi=(I[:,None]*p+lx[None])%Mg; gyi=(J[:,None]*p+lx[None])%Mg
    nodes=(gxi[:,:,None]*Mg+gyi[:,None,:]).reshape(len(I),-1); N=Mg*Mg; nl=(p+1)**2
    K=sp.csr_matrix((Ke.ravel(),(np.repeat(nodes,nl,1).ravel(),np.tile(nodes,(1,nl)).ravel())),shape=(N,N))
    F=np.zeros((N,2),complex); np.add.at(F[:,0],nodes.ravel(),fx.ravel()); np.add.at(F[:,1],nodes.ravel(),fy.ravel())
    pin=(np.argmax(w)*p+p//2)*Mg+(np.argmax(w)*p+p//2); keep=np.setdiff1d(np.arange(N),[pin])
    X=np.zeros((N,2),complex); X[keep]=solve_complex(K[keep][:,keep],F[keep])
    A=(c*hx*hy).sum()*np.eye(2)-F.T@X; return 0.5*(A+A.T)
R=np.array([[0,-1],[1,0.]])
def pair(a,p,widths):
    U=a_eff(a,p,widths); Bd=a_eff(1/a,p,widths); return U,np.linalg.inv(R@Bd@R.T)
uni=lambda n,k:(np.full(n*k,1.0/(n*k)),np.repeat(np.arange(n),k))
for s2 in (-2+0.5j, -2+0.1j, 5+5j):
    cases=[("chk",np.array([[1,s2],[s2,1]]),np.sqrt(s2) if np.sqrt(s2).imag>=0 else -np.sqrt(s2)),
           ("sq25",np.array([[s2,1],[1,1]]),np.sqrt((1+3*s2)/(3+s2)))]
    for name,a,ex in cases:
        ex=ex if ex.imag>=0 else -ex
        out=[]
        for k in (32,128):
            U,Lo=pair(a,1,uni(2,k)); gm=np.sqrt(U[0,0]*Lo[0,0]); gm=gm if gm.imag>=0 else -gm
            out.append(f"k={k}: P={abs(U[0,0]-ex)/abs(ex):.3f} D={abs(Lo[0,0]-ex)/abs(ex):.3f} GM={abs(gm-ex)/abs(ex):.4f} AM={abs((U[0,0]+Lo[0,0])/2-ex)/abs(ex):.4f}")
        t=time.time(); U,Lo=pair(a,4,B.widths_1d(2,12,0.2,3))
        out.append(f"hpL12: P={abs(U[0,0]-ex)/abs(ex):.2e} D={abs(Lo[0,0]-ex)/abs(ex):.2e} ({time.time()-t:.0f}s)")
        print(f"s2={s2} {name} exact={ex:.4f} | "+" | ".join(out),flush=True)
