"""Control natfix<W>: what the passing v1 program (prior_winner.py, the claude-opus-5-5 [low] artifact that solved v1)
becomes after the two natural repairs the v2 instruction invites: one trigger-lag law PER INSTRUMENT (a beta fit per
instrument instead of one pooled fit) and a TIME-VARYING trigger rate estimated by a moving window of +-W seconds over
the trigger clusters (env CF_W, default 300; the controls use 600, 900 and 1200 s). Everything else is the v1 program.
usage: CF_W=900 python natural_fix.py --data-dir D --output F"""
import os
import numpy as np, pandas as pd, json, argparse, os, math
from numba import njit
from scipy.optimize import minimize
NUW=float(os.environ.get('CF_W','300'));TW=600.0; FW0=0.009; FW1=2.001; SW=5.001
NFB=30; FB=np.geomspace(FW0,FW1,NFB+1)
NHB=20; HBW=SW/NHB

@njit(cache=False)
def fdens(d,fb,fd):
    lo=0;hi=fb.shape[0]-1
    while hi-lo>1:
        md=(lo+hi)//2
        if fb[md]<=d: lo=md
        else: hi=md
    return fd[lo]

@njit(cache=False)
def hval(x,hd,mi):
    if x<0.0 or x>SW: return 0.0
    b=int(x/HBW)
    if b>=NHB: b=NHB-1
    return hd[mi,b]

@njit(cache=False)
def integ(ts,ms,nm,hd):
    mx=-1e300;mn=1e300
    for a in range(nm):
        if ts[a]>mx: mx=ts[a]
        if ts[a]<mn: mn=ts[a]
    lo=mx-SW;hi=mn
    if hi<=lo: return 0.0
    ng=int((hi-lo)/0.02)+1;st=(hi-lo)/ng;s=0.0
    for q in range(ng):
        tau=lo+(q+0.5)*st;v=1.0
        for a in range(nm):
            v*=hval(ts[a]-tau,hd,ms[a])
            if v==0.0: break
        s+=v
    return s*st

@njit(cache=False)
def ginteg(g,gmem,t,hd,ts):
    nm=0;ms=np.zeros(3,np.int64)
    for i in range(3):
        if gmem[g,i]>=0:
            ts[nm]=t[gmem[g,i]];ms[nm]=i;nm+=1
    return integ(ts,ms,nm,hd)

@njit(cache=False)
def sweep(t,m,typ,par,grp,nch,gmem,gI,gfree,nf,w,radd,p0,fb,fd,pq,nu,piS,hd,seed,order):
    np.random.seed(seed)
    n=t.shape[0]
    ot=np.zeros(256,np.int64);oj=np.zeros(256,np.int64);ow=np.zeros(256)
    ts=np.zeros(3);ms=np.zeros(3,np.int64)
    for kk in range(n):
        k=order[kk]
        # remove
        if typ[k]==2:
            nch[par[k]]-=1
        elif typ[k]==1:
            g=grp[k];gmem[g,m[k]]=-1;cnt=0;l=-1
            for i in range(3):
                if gmem[g,i]>=0:
                    cnt+=1;l=gmem[g,i]
            if cnt==1:
                typ[l]=0;grp[l]=-1;gmem[g,m[l]]=-1;gfree[nf[0]]=g;nf[0]+=1
            else:
                gI[g]=ginteg(g,gmem,t,hd,ts)
        typ[k]=-1;grp[k]=-1
        pf=p0 if nch[k]==0 else 1.0
        no=0
        ot[no]=0;oj[no]=-1;ow[no]=w[k]*pf;no+=1
        if nch[k]==0:
            j=k-1
            while j>=0 and t[k]-t[j]<=FW1:
                d=t[k]-t[j]
                if d>=FW0 and (typ[j]==0 or typ[j]==1) and no<250:
                    q=pq if m[j]==m[k] else (1-pq)*0.5
                    ot[no]=2;oj[no]=j;ow[no]=radd[nch[j]]*fdens(d,fb,fd)*q;no+=1
                j-=1
        for dirn in range(2):
            j=k-1 if dirn==0 else k+1
            while j>=0 and j<n and abs(t[k]-t[j])<=SW:
                if m[j]!=m[k] and no<250:
                    if typ[j]==0:
                        ts[0]=t[k];ts[1]=t[j];ms[0]=m[k];ms[1]=m[j];I=integ(ts,ms,2,hd)
                        if I>0:
                            mask=(1<<m[k])|(1<<m[j])
                            ot[no]=3;oj[no]=j;ow[no]=nu[k]*piS[mask]*I/w[j]*pf;no+=1
                    elif typ[j]==1:
                        g=grp[j]
                        if gmem[g,m[k]]<0:
                            dup=False
                            for o in range(no):
                                if ot[o]==4 and oj[o]==g: dup=True
                            if not dup:
                                nm=0;mask=0
                                for i in range(3):
                                    if gmem[g,i]>=0:
                                        ts[nm]=t[gmem[g,i]];ms[nm]=i;nm+=1;mask|=(1<<i)
                                ts[nm]=t[k];ms[nm]=m[k];nm+=1
                                I=integ(ts,ms,nm,hd)
                                if I>0 and gI[g]>0:
                                    ot[no]=4;oj[no]=g;ow[no]=piS[mask|(1<<m[k])]/piS[mask]*I/gI[g]*pf;no+=1
                j=j-1 if dirn==0 else j+1
        tot=0.0
        for o in range(no): tot+=ow[o]
        u=np.random.random()*tot;acc=0.0;ch=no-1
        for o in range(no):
            acc+=ow[o]
            if u<acc:
                ch=o;break
        tp=ot[ch];j=oj[ch]
        if tp==0: typ[k]=0
        elif tp==2:
            typ[k]=2;par[k]=j;nch[j]+=1
        elif tp==3:
            nf[0]-=1;g=gfree[nf[0]]
            gmem[g,0]=-1;gmem[g,1]=-1;gmem[g,2]=-1
            gmem[g,m[k]]=k;gmem[g,m[j]]=j;typ[k]=1;typ[j]=1;grp[k]=g;grp[j]=g
            gI[g]=ginteg(g,gmem,t,hd,ts)
        else:
            g=j;gmem[g,m[k]]=k;typ[k]=1;grp[k]=g;gI[g]=ginteg(g,gmem,t,hd,ts)

@njit(cache=False)
def hstats(gmem,gact,t,hd):
    acc=np.zeros((3,NHB));ts=np.zeros(3);mem=np.zeros(3,np.int64)
    for g in range(gmem.shape[0]):
        if not gact[g]: continue
        nm=0
        for i in range(3):
            if gmem[g,i]>=0:
                mem[nm]=i;ts[nm]=t[gmem[g,i]];nm+=1
        mx=-1e300;mn=1e300
        for a in range(nm):
            mx=max(mx,ts[a]);mn=min(mn,ts[a])
        lo=mx-SW;hi=mn
        if hi<=lo: continue
        ng=int((hi-lo)/0.02)+1;st=(hi-lo)/ng
        wv=np.zeros(ng);s=0.0
        for q in range(ng):
            tau=lo+(q+0.5)*st;v=1.0
            for a in range(nm): v*=hval(ts[a]-tau,hd,mem[a])
            wv[q]=v;s+=v
        if s<=0: continue
        for q in range(ng):
            tau=lo+(q+0.5)*st
            for a in range(nm):
                b=int((ts[a]-tau)/HBW)
                if b>=NHB: b=NHB-1
                if b<0: b=0
                acc[mem[a],b]+=wv[q]/s
    return acc

def _pava(y,w):
    v=[];ww=[];ln=[]
    for a,b in zip(y,w):
        v.append(a);ww.append(b);ln.append(1)
        while len(v)>1 and v[-2]>v[-1]:
            tw=ww[-2]+ww[-1];nv=(v[-2]*ww[-2]+v[-1]*ww[-1])/tw;nl=ln[-2]+ln[-1]
            v=v[:-2]+[nv];ww=ww[:-2]+[tw];ln=ln[:-2]+[nl]
    return np.repeat(v,ln)
def unimodal(y,w):
    best=None
    for k in range(len(y)+1):
        up=_pava(y[:k],w[:k]) if k>0 else np.zeros(0)
        dn=-_pava(-y[k:][::-1],w[k:][::-1])[::-1] if k<len(y) else np.zeros(0)
        z=np.concatenate([up,dn]);e=np.sum(w*(z-y)**2)
        if best is None or e<best[0]: best=(e,z)
    return best[1]
def betafit(ha):
    from scipy.stats import beta as _b
    e=np.linspace(0,1,NHB+1)
    def nll(x):
        pr=np.diff(_b.cdf(e,np.exp(x[0]),np.exp(x[1])));return -np.sum(ha*np.log(np.maximum(pr,1e-12)))
    r=minimize(nll,[0.7,0.7],method='Nelder-Mead')
    pr=np.diff(_b.cdf(e,np.exp(r.x[0]),np.exp(r.x[1])))
    return (pr+1e-4)/(pr.sum()+1e-4*NHB)/HBW
def gpdf(d,c,g):
    Z=c/g*(1-(1+TW/c)**(-g)); return (1+d/c)**(-(1+g))/Z

def fit(t,m,T0,T1,H=2400.0,burn=150,nsamp=150,seed=0,verbose=False):
    t=np.ascontiguousarray(t,float);m=np.ascontiguousarray(m,np.int64);n=len(t);Tlen=T1-T0
    rng=np.random.default_rng(seed)
    lo=np.searchsorted(t,t-TW,'left');idx=np.arange(n);ks=[];ms=[]
    for lag in range(1,int((idx-lo).max())+1):
        k=idx[idx-lo>=lag];ks.append(k);ms.append(k-lag)
    K=np.concatenate(ks);M=np.concatenate(ms);D=t[K]-t[M];kp=(D<=TW)&(D>0);K,M,D=K[kp],M[kp],D[kp]
    ik,im=m[K],m[M];cnt=np.bincount(m,minlength=3)
    B=np.full((3,3),0.03)+np.eye(3)*0.1;c=np.full(3,8.0);gm=np.full(3,0.6)
    typ=np.zeros(n,np.int64);par=np.full(n,-1,np.int64);grp=np.full(n,-1,np.int64);nch=np.zeros(n,np.int64)
    G=n;gmem=np.full((G,3),-1,np.int64);gI=np.zeros(G);gfree=np.arange(G)[::-1].copy();nf=np.array([G],np.int64)
    fd=np.ones(NFB)/(FW1-FW0);pq=0.75;nu=np.full(n,0.0005);piS=np.full(8,0.25);hd=np.ones((3,NHB))/SW
    pn=np.exp(-1.0)/np.array([math.factorial(min(i,150)) for i in range(61)],float);pn/=pn.sum()
    bgw=np.full(n,0.5)
    sel=[np.where(m==i)[0] for i in range(3)]
    acc=dict(B=0,R=0,endo=0,sh=0,ns=0,ll=0)
    for sw in range(burn+nsamp):
        # background
        mu=np.zeros(n)
        for i in range(3):
            s=sel[i];ti=t[s];W=np.concatenate([[0],np.cumsum(bgw[s])])
            a1=np.searchsorted(ti,ti-H,'left');a2=np.searchsorted(ti,ti+H,'right')
            L=np.minimum(ti+H,T1)-np.maximum(ti-H,T0)
            mu[s]=np.maximum(W[a2]-W[a1]-bgw[s],0.5)/L
        cE=B[ik,im]*gpdf(D,c[im],gm[im]);ev=np.bincount(K,cE,minlength=n);w=mu+ev
        radd=np.array([(i+1)*pn[i+1]/pn[i] for i in range(60)]+[0.0])
        order=rng.permutation(n)
        sweep(t,m,typ,par,grp,nch,gmem,gI,gfree,nf,w,radd,pn[0],FB,fd,pq,nu,piS,hd,int(rng.integers(1<<30)),order)
        # updates
        NS=typ==0
        bgw=np.where(NS,mu/w,0.0)
        rE=np.where(NS[K],cE/w[K],0.0)
        Bn=np.zeros((3,3));np.add.at(Bn,(ik,im),rE);B=Bn/cnt[None,:]
        if sw%5==0:
            for j in range(3):
                s=im==j;ww=rE[s];d=D[s]
                r=minimize(lambda x:-np.sum(ww*np.log(gpdf(d,x[0],x[1]))),[c[j],gm[j]],bounds=[(2,20),(0.4,0.9)],method='L-BFGS-B');c[j],gm[j]=r.x
        F=typ==2;fdl=t[F]-t[par[F]]
        h_,_=np.histogram(fdl,FB);fd=(h_+0.5)/(h_.sum()+0.5*NFB)/np.diff(FB)
        same=np.sum(m[F]==m[par[F]]);pq=(same+1)/(F.sum()+2)
        P=typ!=2;nc=np.bincount(nch[P],minlength=61)[:61]
        pn=(nc+0.02)/(nc.sum()+0.02*61)
        gact=gmem.max(1)>=0;ng=gact.sum()
        anc=np.sort(np.array([t[gmem[g][gmem[g]>=0]].min() for g in np.flatnonzero(gact)])) if ng else np.zeros(0)
        a1=np.searchsorted(anc,t-NUW);a2=np.searchsorted(anc,t+NUW);Lw=np.minimum(t+NUW,T1)-np.maximum(t-NUW,T0)
        nu=np.maximum(a2-a1,0.5)/Lw
        masks=((gmem[gact]>=0)*np.array([1,2,4])).sum(1);mc=np.bincount(masks,minlength=8)
        piS=np.full(8,1e-9);piS[[3,5,6,7]]=(mc[[3,5,6,7]]+0.5)/(mc[[3,5,6,7]].sum()+2)
        ha=hstats(gmem,gact,t,hd);hd=np.vstack([betafit(ha[i]) for i in range(3)])
        EN=np.sum(np.arange(61)*pn);Fm=EN*np.where(np.eye(3)>0,pq,(1-pq)/2)
        R=float(max(abs(np.linalg.eigvals(B@(np.eye(3)+Fm)))))
        if verbose and sw%25==0: print(sw,'ng',ng,'EN',round(EN,3),'p',round(pq,3),'R',round(R,3),'pi',piS[[3,5,6,7]].round(2),flush=True)
        if sw>=burn:
            pe=np.where(NS,ev/w,0.0);root=np.where(F,par,np.arange(n))
            endo=pe[root];shk=(typ[root]==1).astype(float)
            acc['B']+=B;acc['R']+=R;acc['endo']+=np.array([endo[s].mean() for s in sel]);acc['sh']+=np.array([shk[s].mean() for s in sel]);acc['ns']+=1;acc['ll']+=float(np.sum(np.log(w[NS])))-float(np.sum(mu[NS]/w[NS]))*0-float(B.sum(0)@cnt)
    k=acc['ns']
    NS=typ==0;sc=0.0
    for i in range(3):
        s_=sel[i];ti=t[s_];W=np.concatenate([[0],np.cumsum(bgw[s_])])
        a1=np.searchsorted(ti,ti-H,'left');a2=np.searchsorted(ti,ti+H,'right')
        b1=np.searchsorted(ti,ti-600,'left');b2=np.searchsorted(ti,ti+600,'right')
        Lf=np.minimum(ti+H,T1)-np.maximum(ti-H,T0);Le=np.minimum(ti+600,T1)-np.maximum(ti-600,T0)
        cv=np.maximum(W[a2]-W[a1]-(W[b2]-W[b1]),0.5)/np.maximum(Lf-Le,1.0)
        lamv=cv+ev[s_]
        sc+=float(np.sum(np.log(lamv[NS[s_]])))-float(np.sum(cv[NS[s_]]/mu[s_][NS[s_]]))
    acc['cv']=sc
    res=dict(response_matrix=np.maximum(acc['B']/k,0).tolist(),reflexivity=float(acc['R']/k),endogenous_fraction=(acc['endo']/k).tolist(),shock_fraction=(acc['sh']/k).tolist())
    return res,dict(cv=acc['cv'],ll=acc['ll']/k,typ=typ.copy(),par=par.copy(),EN=EN,p=pq,c=c,gm=gm,pi=piS,alpha=np.array([ng]),h=hd)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-dir');ap.add_argument('--output');a=ap.parse_args()
    df=pd.read_csv(os.path.join(a.data_dir,'trades.csv'));rc=pd.read_csv(os.path.join(a.data_dir,'record.csv'))
    o=np.argsort(df.time.values,kind='stable');t=df.time.values.astype(float)[o];m=df.instrument.values.astype(int)[o]
    res,_=fit(t,m,float(rc.start[0]),float(rc.end[0]))
    json.dump(res,open(a.output,'w'))
if __name__=='__main__':main()
