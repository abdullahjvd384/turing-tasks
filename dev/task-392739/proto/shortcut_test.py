# Truth (graded hp bracket) vs shortcuts on random pixel patterns.
import numpy as np, time, sys
import bounds_hp as B
def uniform_bracket(a,k,p=1):
    # uniform mesh: k elements per pixel, Q_p; reuse assembler by monkeypatching widths
    n=a.shape[0]; old=B.widths_1d
    B.widths_1d=lambda n_,L,q,nb: (np.full(n_*k,1.0/(n_*k)), np.repeat(np.arange(n_),k))
    try: U,Lo,N=B.bracket(a,p,0,0,0)
    finally: B.widths_1d=old
    return U,Lo
def wiener(a):
    # series-parallel bounds for xx: rows in series then parallel, and the reverse
    H=lambda v,ax: 1/np.mean(1/v,axis=ax); A=lambda v,ax: np.mean(v,axis=ax)
    up=A(H(a,0),0); lo=H(A(a,1),0)   # a[i,j]: i = x index
    return up,lo
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 1)
n=int(sys.argv[2]) if len(sys.argv)>2 else 4; kappa=float(sys.argv[3]) if len(sys.argv)>3 else 100.0; pfrac=float(sys.argv[4]) if len(sys.argv)>4 else 0.5
a=np.where(rng.random((n,n))<pfrac,kappa,1.0)
print("pattern\n",(a>1).astype(int))
for L in (10,13):
    t=time.time(); U,Lo,N=B.bracket(a,4,L,0.2,3)
    print(f"hp L={L} N={N}: U={np.round(U,5).tolist()} Lo={np.round(Lo,5).tolist()} gap_xx={(U[0,0]-Lo[0,0])/U[0,0]:.2e} {time.time()-t:.0f}s",flush=True)
T=0.5*(U+Lo)
for k in (16,64,128):
    t=time.time(); Uu,Lu=uniform_bracket(a,k)
    gm=np.sqrt(Uu[0,0]*Lu[0,0]); am=0.5*(Uu[0,0]+Lu[0,0])
    print(f"uniform Q1 {k}/pixel: U_err={(Uu[0,0]-T[0,0])/T[0,0]:+.3f} L_err={(Lu[0,0]-T[0,0])/T[0,0]:+.3f} geomean_err={(gm-T[0,0])/T[0,0]:+.4f} arith_err={(am-T[0,0])/T[0,0]:+.4f} yy_geomean_err={(np.sqrt(Uu[1,1]*Lu[1,1])-T[1,1])/T[1,1]:+.4f} {time.time()-t:.0f}s",flush=True)
up,lo=wiener(a); print(f"wiener bounds xx: up={up:.4f} lo={lo:.4f} geomean_err={(np.sqrt(up*lo)-T[0,0])/T[0,0]:+.4f}")
print("truth mid xx,yy,xy:",T[0,0],T[1,1],T[0,1])
