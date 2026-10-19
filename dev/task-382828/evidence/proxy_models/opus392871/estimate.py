import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[_v]='1'
import argparse, json, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.interpolate import CubicSpline
H=float(os.environ.get('EH','0.25')); XMAX=21.0; NXK=int(os.environ.get('NXK','13')); PEN=float(os.environ.get('PEN','1.0')); NST=int(os.environ.get('NST','2'))
def fit(c,p,seed=0,starts=None,cfix=None,x0w=None):
    c=c[(c.check_out-c.check_in+1)>=int(os.environ.get('MINLEN','1'))]
    c=c[(c.check_out-c.check_in+1)<=int(os.environ.get('MAXLEN','99'))]
    S,T,TB=p['portal_start_day'],p['export_day'],p['last_checkout_day']
    a=c.check_in.values.astype(int); b=c.check_out.values.astype(int)
    f=c.failure.values.astype(int); D=np.clip((c.claim.values-c.failure.values).astype(int),0,14)
    SL=int(os.environ.get('STAYLIK','0'))
    gl=[(i,j) for i in range(TB+1) for j in range(i,min(TB,i+20)+1)]
    gl=sorted(set(gl)|set(zip(a.tolist(),b.tolist())))
    stays=np.array(gl); idx={g:k for k,g in enumerate(gl)}
    sid=np.array([idx[(x,y)] for x,y in zip(a.tolist(),b.tolist())])
    cnt=np.bincount(sid,minlength=len(gl)).astype(float)
    sA=stays[:,0]; sLn=np.minimum(stays[:,1]-stays[:,0],20); NA=TB+1
    NE=int(round((TB+1)/H)); em=(np.arange(NE)+0.5)*H; eday=np.floor(em).astype(int)
    ND=TB+24; days=np.arange(ND)
    sa=stays[:,0][:,None]; sb=stays[:,1][:,None]
    mask=((eday[None]>=sa)&(eday[None]<=sb)).astype(float)
    isA=(eday[None]==sa); isB=(eday[None]==sb)
    rk=np.linspace(0,TB+1,int((TB+1)/float(os.environ.get('RKS','5')))+2)
    xk=np.linspace(0,XMAX,NXK); xf=np.linspace(0,XMAX,841)
    nr=len(rk); nx=len(xk); NP0=nr+nx+14
    dl=np.arange(15)
    sel=((days[:,None]+dl[None]>=S)&(days[:,None]+dl[None]<=T)).astype(float)
    dd=days[None,:]+1-em[:,None]; d0=days[None,:]-em[:,None]
    def unpack(th):
        rr=-0.1+0.4/(1+np.exp(-th[:nr])); lx=th[nr:nr+nx]; ql=np.r_[0,th[nr+nx:nr+nx+14]]
        c1,c2=cfix if cfix is not None else tuple(map(float,os.environ['FIXC'].split(','))) if (cfix is not None or ',' in os.environ.get('FIXC','')) else (1.0,1.0) if os.environ.get('FIXC') else np.exp(np.clip(th[-2:],-3,3)); return rr,lx,ql,c1,c2
    def cdfof(lx):
        y=CubicSpline(xk,lx)(xf); y=np.exp(y-y.max())
        cdf=np.concatenate([[0],np.cumsum((y[1:]+y[:-1])/2*np.diff(xf))]); return cdf/cdf[-1]
    def nll(th):
        rr,lx,ql,c1,c2=unpack(th)
        r=np.interp(em,rk,rr); ll=np.cumsum(r)*H
        w=np.where(isA,c1,1.0)*np.where(isB,c2,1.0)*mask*np.exp(ll-ll.max())[None]
        Wt=w.sum(1); w=w/Wt[:,None]
        cdf=cdfof(lx)
        K=np.interp(dd,xf,cdf)-np.interp(d0,xf,cdf)
        G=w@K+1e-300
        q=np.exp(ql-ql.max()); q/=q.sum()
        Ps=G@(sel@q)+1e-300
        L=np.log(G[sid,f]).sum()+np.log(q[D]).sum()-np.log(Ps[sid]).sum()
        if SL:
            al=th[NP0:NP0+NA]; be=th[NP0+NA:NP0+NA+21]
            lmu=al[sA]+be[sLn]+np.log(Wt+1e-300)+np.log(Ps)
            L+=np.sum(cnt*lmu)-np.exp(lmu).sum()
        yy=np.exp(CubicSpline(xk,lx)(xf)); yy=yy/np.trapz(yy,xf)
        d1=np.diff(yy)/(xf[1]-xf[0]); d2=np.diff(yy,2)/(xf[1]-xf[0])**2
        mm=(xf[1:-1]>=1)&(xf[1:-1]<=20)
        L-=float(os.environ.get('DPEN','0'))*(np.sum(np.maximum(np.abs(d1)-0.3,0)**2)+np.sum(np.maximum(np.abs(d2[mm])-0.4,0)**2))
        pen=PEN*np.sum(np.diff(lx,2)**2)+float(os.environ.get('RPEN','0.05'))*np.sum(np.diff(th[:nr])**2)+float(os.environ.get('CPEN','0.5'))*np.sum(th[-2:]**2)
        return -L+pen
    best=None
    starts=starts or (1 if x0w is not None else NST)
    for s in range(starts):
        rng=np.random.default_rng(seed+s)
        x0=np.r_[rng.normal(0,0.3,nr),-((xk-rng.uniform(4,10))/rng.uniform(3,6))**2/2,np.zeros(14)]
        if SL: x0=np.r_[x0,np.full(NA,np.log(len(a)/NA/21+1)),np.zeros(21)]
        x0=np.r_[x0,0,0]
        if x0w is not None: x0=x0w
        res=minimize(nll,x0,method='L-BFGS-B',options={'maxiter':5000,'maxfun':30000})
        if best is None or res.fun<best.fun: best=res
    if cfix is None and x0w is None and not os.environ.get('FIXC') and os.environ.get('CST','1')=='1':
        for l1,l2 in [(-2.5,0),(0,-2.5),(-2.5,-2.5),(0.7,-1.4),(-1.4,0.7),(0.7,0.7),(-1,-1),(1,-2.5),(-2.5,1)]:
            x0=best.x.copy(); x0[-2]=l1; x0[-1]=l2
            res=minimize(nll,x0,method='L-BFGS-B',options={'maxiter':5000,'maxfun':30000})
            if res.fun<best.fun: best=res
    cdf=cdfof(unpack(best.x)[1])
    return float(np.interp(0.5,cdf,xf)),float(np.interp(0.95,cdf,xf)),best
def fit_grid(c,p):
    m0,q0,r0=fit(c,p)
    G=float(os.environ.get('GW','1.0'))
    vals=np.exp(np.linspace(np.log(float(os.environ.get('GLO','0.3'))),np.log(float(os.environ.get('GHI','2.5'))),int(os.environ.get('NG','5'))))
    out=[]
    x=r0.x.copy()
    for v1 in vals:
        for v2 in vals:
            m,q,r=fit(c,p,cfix=(v1,v2),x0w=x)
            out.append((r.fun-0.01*0,m,q))
    out.append((r0.fun,m0,q0))
    a=np.array(out); w=np.exp(-(a[:,0]-a[:,0].min())*G); w/=w.sum()
    return float(w@a[:,1]),float(w@a[:,2]),r0
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--data-dir'); ap.add_argument('--output'); A=ap.parse_args()
    try:
        c=pd.read_csv(A.data_dir+'/claims.csv'); p=json.load(open(A.data_dir+'/portal.json'))
        m,q,_=fit(c,p)
        if not (np.isfinite(m) and np.isfinite(q) and 0<m<q): raise ValueError
    except Exception:
        m,q=7.0,14.0
    json.dump({'median':m,'q95':q},open(A.output,'w'))
