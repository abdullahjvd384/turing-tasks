import os, sys, json, argparse, math
os.environ.setdefault('NUMBA_CACHE_DIR', '/tmp/nbcache_est')
import numpy as np, pandas as pd
from numba import njit
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sun

PE = np.array([0,2,5,10,15,20,30,45,60,90,120,180,240,300,400,500,600,750,900.0])
NH = 400
HL0 = math.log(0.01); HSTEP = (math.log(480.0)-math.log(0.01))/(NH-1)

@njit(cache=False)
def gcdf(s,c,g,F):
    if s<=0.3: return 0.0
    if s>=480.3: return 1.0
    return (1.0-(1.0+(s-0.3)/c)**(-g))/F
@njit
def gpdf(s,c,g,F):
    if s<0.3 or s>480.3: return 0.0
    return g/c*(1.0+(s-0.3)/c)**(-1.0-g)/F
@njit
def psif(u,PE,PV):
    if u>=900.0 or u<0.0: return 1.0
    b=np.searchsorted(PE,u,side='right')-1
    return PV[b]
@njit
def rbin(d):
    b=int((d-0.2)/0.2)
    if b<0: b=0
    if b>13: b=13
    return b
@njit
def hbin(d):
    x=d-0.3
    if x<0.01: return 0
    b=int((math.log(x)-HL0)/HSTEP)+1
    if b>NH-1: b=NH-1
    return b

@njit
def build_phi(T,ts,S,PE,PV,phig,phic):
    n=len(ts); last=-1e18; k=0
    for c in range(T):
        x=c+0.5
        while k<n and ts[k]<x:
            if S[k]: last=ts[k]
            k+=1
        phig[c]=psif(x-last,PE,PV)
    last=-1e18
    for m in range(n):
        phic[m]=psif(ts[m]-last,PE,PV)
        if S[m]: last=ts[m]

@njit
def compute_state(ts,lab,S,widc,bidc,lo,hi,lo2,hi2,mw,a,h,A,pi,C,Gm,Fs,mu,rv,lamu,lams):
    n=len(ts)
    for m in range(n):
        i=lab[m]; w=widc[m]; b=bidc[m]
        v=mw[w]*a[i,b]+1e-12
        for l in range(lo[m],hi[m]):
            d=ts[m]-ts[l]
            if S[l]:
                for j in range(3): v+=pi[j]*A[i,j]*gpdf(d,C[j],Gm[j],Fs[j])
            else:
                j=lab[l]; v+=A[i,j]*gpdf(d,C[j],Gm[j],Fs[j])
        lamu[m]=v
        s=mw[w]*h[b]+1e-12
        for l in range(lo2[m],hi2[m]):
            if S[l]: s+=mu*rv[rbin(ts[m]-ts[l])]
        lams[m]=s

@njit
def parent_w(Sl,labl,A,pi,out):
    for j in range(3):
        at=A[0,j]+A[1,j]+A[2,j]
        if Sl: out[j]=pi[j]*at
        else: out[j]=at if j==labl else 0.0

@njit
def build_U(T,ts,lab,S,dayg,cw,cb,mw,a,A,pi,C,Gm,Fs,U):
    for c in range(T):
        if dayg[c]: U[c]=mw[cw[c]]*(a[0,cb[c]]+a[1,cb[c]]+a[2,cb[c]])
        else: U[c]=0.0
    wt=np.zeros(3)
    for l in range(len(ts)):
        tl=ts[l]; parent_w(S[l],lab[l],A,pi,wt)
        c0=int(tl+0.3); c1=min(int(tl+480.3)+1,T)
        for c in range(c0,c1):
            v=0.0
            for j in range(3):
                if wt[j]!=0.0: v+=wt[j]*(gcdf(c+1-tl,C[j],Gm[j],Fs[j])-gcdf(c-tl,C[j],Gm[j],Fs[j]))
            U[c]+=v

@njit
def estep(ts,lab,S,widc,bidc,lo,hi,lo2,hi2,mw,a,h,A,pi,C,Gm,Fs,mu,rv,lamu,lams,NW,NB):
    Nbg=np.zeros((3,NW,NB)); Nimm=np.zeros((NW,NB)); R=np.zeros((3,3)); H=np.zeros((3,NH))
    RH=np.zeros(14); Nrel=0.0; resp=np.zeros(3)
    for m in range(len(ts)):
        w=widc[m]; b=bidc[m]
        if S[m]:
            Nimm[w,b]+=mw[w]*h[b]/lams[m]
            for l in range(lo2[m],hi2[m]):
                if S[l]:
                    d=ts[m]-ts[l]; q=mu*rv[rbin(d)]/lams[m]; Nrel+=q; RH[rbin(d)]+=q
        else:
            i=lab[m]; bg=mw[w]*a[i,b]; Nbg[i,w,b]+=bg/lamu[m]; resp[i]+=1.0-bg/lamu[m]
            for l in range(lo[m],hi[m]):
                d=ts[m]-ts[l]; hb=hbin(d)
                if S[l]:
                    for j in range(3):
                        q=pi[j]*A[i,j]*gpdf(d,C[j],Gm[j],Fs[j])/lamu[m]; R[i,j]+=q; H[j,hb]+=q
                else:
                    j=lab[l]; q=A[i,j]*gpdf(d,C[j],Gm[j],Fs[j])/lamu[m]; R[i,j]+=q; H[j,hb]+=q
    return Nbg,Nimm,R,H,RH,Nrel,resp

@njit
def comp_stats(T,ts,lab,S,dayg,cw,cb,phig,U,pi,C,Gm,Fs,PE,NW,NB):
    S1=np.zeros((NW,NB)); D=np.zeros((NW,NB)); nb=len(PE)-1
    Eb=np.zeros(nb); Nb=np.zeros(nb); last=-1e18; k=0; n=len(ts)
    for c in range(T):
        x=c+0.5
        while k<n and ts[k]<x:
            if S[k]: last=ts[k]
            k+=1
        if dayg[c]:
            S1[cw[c],cb[c]]+=phig[c]; D[cw[c],cb[c]]+=1.0
            u=x-last
            if u<900.0:
                Eb[np.searchsorted(PE,u,side='right')-1]+=U[c]
    last=-1e18
    for m in range(n):
        u=ts[m]-last
        if (not S[m]) and u<900.0 and u>=0: Nb[np.searchsorted(PE,u,side='right')-1]+=1.0
        if S[m]: last=ts[m]
    Gs=np.zeros(3)
    for l in range(n):
        tl=ts[l]; c0=int(tl+0.3); c1=min(int(tl+480.3)+1,T)
        for j in range(3):
            if S[l]: wt=pi[j]
            elif lab[l]==j: wt=1.0
            else: continue
            g=0.0
            for c in range(c0,c1):
                if dayg[c]: g+=phig[c]*(gcdf(c+1-tl,C[j],Gm[j],Fs[j])-gcdf(c-tl,C[j],Gm[j],Fs[j]))
            Gs[j]+=wt*g
    return S1,D,Eb,Nb,Gs

@njit
def dUcell(c,tk,wt,C,Gm,Fs):
    v=0.0
    for j in range(3):
        if wt[j]!=0.0: v+=wt[j]*(gcdf(c+1-tk,C[j],Gm[j],Fs[j])-gcdf(c-tk,C[j],Gm[j],Fs[j]))
    return v

@njit
def sweep(T,ts,lab,cand,S,lamu,lams,phic,phig,U,dayg,PE,PV,A,pi,C,Gm,Fs,mu,rv,fsk,fnk,seed,pk):
    np.random.seed(seed); n=len(ts); ws=np.zeros(3); wn=np.zeros(3)
    for k in range(n):
        if not cand[k]: continue
        tk=ts[k]; lk=lab[k]
        parent_w(True,lk,A,pi,ws); parent_w(False,lk,A,pi,wn)
        tp=-1e18; l=k-1
        while l>=0 and tk-ts[l]<900.0:
            if S[l]:
                tp=ts[l]; break
            l-=1
        tq=1e18; m=k+1
        while m<n and ts[m]-tk<900.0:
            if S[m]:
                tq=ts[m]; break
            m+=1
        end=min(tq,tk+900.0)
        Ls=math.log(pi[lk]*fsk[k]*lams[k]+1e-300)
        Ln=math.log(fnk[k]*phic[k]*lamu[k]+1e-300) if fnk[k]>0 else -1e300
        lim=max(tk+480.3,end)
        m=k+1
        while m<n and ts[m]<=lim:
            d=ts[m]-tk
            if not S[m]:
                i=lab[m]; cs=0.0
                for j in range(3): cs+=pi[j]*A[i,j]*gpdf(d,C[j],Gm[j],Fs[j])
                cn=A[i,lk]*gpdf(d,C[lk],Gm[lk],Fs[lk])
                base=lamu[m]-(cs if S[k] else cn)
                if ts[m]<end:
                    ps=psif(d,PE,PV); pn=psif(ts[m]-tp,PE,PV)
                else:
                    ps=phic[m]; pn=ps
                Ls+=math.log(ps*max(base+cs,1e-300)); Ln+=math.log(pn*max(base+cn,1e-300))
            elif d>=0.2 and d<=3.0:
                rr=mu*rv[rbin(d)]
                base=lams[m]-(rr if S[k] else 0.0)
                Ls+=math.log(max(base+rr,1e-300)); Ln+=math.log(max(base,1e-300))
            m+=1
        Ls-=mu
        c0=int(tk); c1=min(T,int(lim+1.0)+1)
        for c in range(c0,c1):
            if not dayg[c]: continue
            x=c+0.5
            us=dUcell(c,tk,ws,C,Gm,Fs); un=dUcell(c,tk,wn,C,Gm,Fs)
            base=U[c]-(us if S[k] else un)
            if x>tk and x<end:
                ps=psif(x-tk,PE,PV); pn=psif(x-tp,PE,PV)
            else:
                ps=phig[c]; pn=ps
            Ls-=ps*(base+us); Ln-=pn*(base+un)
        dl=Ls-Ln
        if dl>50: p=1.0
        elif dl<-50: p=0.0
        else: p=1.0/(1.0+math.exp(-dl))
        pk[k]=p
        new=np.random.random()<p
        if new!=S[k]:
            for c in range(c0,c1):
                x=c+0.5
                us=dUcell(c,tk,ws,C,Gm,Fs); un=dUcell(c,tk,wn,C,Gm,Fs)
                if dayg[c] or True:
                    U[c]+= (us-un) if new else (un-us)
                if x>tk and x<end:
                    phig[c]=psif(x-tk,PE,PV) if new else psif(x-tp,PE,PV)
            m=k+1
            while m<n and ts[m]<=lim:
                d=ts[m]-tk; i=lab[m]
                cs=0.0
                for j in range(3): cs+=pi[j]*A[i,j]*gpdf(d,C[j],Gm[j],Fs[j])
                cn=A[i,lk]*gpdf(d,C[lk],Gm[lk],Fs[lk])
                lamu[m]+= (cs-cn) if new else (cn-cs)
                if ts[m]<end and d>0:
                    phic[m]=psif(d,PE,PV) if new else psif(ts[m]-tp,PE,PV)
                if d>=0.2 and d<=3.0:
                    rr=mu*rv[rbin(d)]
                    lams[m]+= rr if new else -rr
                m+=1
            S[k]=new

@njit
def kern_expo(T,ts,lab,S,dayg,phig,pi):
    Ex=np.zeros((3,481)); Wt=np.zeros(3)
    for l in range(len(ts)):
        tl=ts[l]
        for j in range(3):
            if S[l]: w=pi[j]
            elif lab[l]==j: w=1.0
            else: continue
            Wt[j]+=w
            for k in range(481):
                c=int(tl+0.3+k+0.5)
                if c<T and dayg[c]: Ex[j,k]+=w*phig[c]
    for j in range(3):
        if Wt[j]>0: Ex[j]/=Wt[j]
    return Ex

def iso_inc(y,w):
    # pool adjacent violators, nondecreasing
    blocks=[]
    for yi,wi in zip(y,w):
        blocks.append([yi*wi,wi,1])
        while len(blocks)>1 and blocks[-2][0]/max(blocks[-2][1],1e-12)>blocks[-1][0]/max(blocks[-1][1],1e-12):
            b=blocks.pop(); blocks[-1][0]+=b[0]; blocks[-1][1]+=b[1]; blocks[-1][2]+=b[2]
    out=[]
    for s,wt,c in blocks: out+= [s/max(wt,1e-12)]*c
    return np.array(out)

def fit_kernel(Hj,c0,g0,Exj=None):
    e=np.concatenate([[0.3],0.3+np.exp(HL0+HSTEP*np.arange(NH-1)),[480.3]])
    if Hj.sum()<5: return c0,g0
    mid=np.clip(((e[:-1]+e[1:])/2-0.3).astype(int),0,480)
    ex=np.maximum(Exj[mid],1e-6) if (Exj is not None and os.environ.get('EST_EXP')) else np.ones(NH)
    km=float(os.environ.get('EST_KMAX','1000')); keep=e[1:]<=km+0.3
    Hj=Hj*keep; ex=ex*keep; tot=Hj.sum()
    if tot<5: return c0,g0
    def nll(p):
        c,g=p; F=1-(1+480/c)**(-g)
        G=(1-(1+(e-0.3)/c)**(-g))/F
        pr=np.maximum(np.diff(G),1e-300)
        return -np.sum(Hj*np.log(pr))+tot*np.log(np.sum(pr*ex))
    r=minimize(nll,[c0,g0],bounds=[(2,15),(0.5,1)],method='L-BFGS-B')
    return float(r.x[0]),float(r.x[1])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-dir'); ap.add_argument('--output')
    ap.add_argument('--iters',type=int,default=60); ap.add_argument('--burn',type=int,default=25)
    ap.add_argument('--win',type=float,default=3600.0); ap.add_argument('--nb',type=int,default=24)
    ar=ap.parse_args()
    df=pd.read_csv(os.path.join(ar.data_dir,'calls.csv'))
    rec=pd.read_csv(os.path.join(ar.data_dir,'record.csv'))
    T=int(math.ceil(float(rec['end'].iloc[0])))
    ts=df['time'].values.astype(np.float64); lab=df['species'].values.astype(np.int64); fr=df['peak_khz'].values.astype(np.float64)
    o=np.argsort(ts,kind='stable'); ts,lab,fr=ts[o],lab[o],fr[o]
    n=len(ts); nday=int(math.ceil(T/86400))
    SN=sun.civil(nday)
    PAD=60.0
    dn=SN[:,0]-PAD; dk=SN[:,1]+PAD
    NB=ar.nb; W=ar.win; K=int(math.ceil((dk-dn).max()/W)); NW=nday*K
    cx=np.arange(T)+0.5; cd=np.minimum((cx//86400).astype(int),nday-1)
    dayg=(cx>=dn[cd])&(cx<=dk[cd])
    cw=np.clip(cd*K+((cx-dn[cd])//W).astype(int),0,NW-1).astype(np.int64)
    cw=np.where(dayg,cw,cd*K+np.clip(((cx-dn[cd])//W).astype(int),0,K-1))
    cb=np.clip(((cx-dn[cd])/(dk[cd]-dn[cd])*NB).astype(int),0,NB-1).astype(np.int64)
    tc=np.minimum(ts.astype(np.int64),T-1); widc=cw[tc].copy(); bidc=cb[tc].copy()
    lo=np.searchsorted(ts,ts-480.3,'left'); hi=np.searchsorted(ts,ts-0.3,'right')
    lo2=np.searchsorted(ts,ts-3.0,'left'); hi2=np.searchsorted(ts,ts-0.2,'right')
    forced=fr>9.005; cand=(fr>=6.795)&~forced
    # freq bins
    bns=np.clip(((fr-1.495)/0.1).astype(int),0,75); bs=np.clip(((fr-6.795)/0.1).astype(int),0,24)
    # init
    rng=np.random.default_rng(1)
    hiF=fr>=6.795
    near=np.zeros(n,bool)
    j2=np.searchsorted(ts,ts+3.0,'right')
    for m in np.where(hiF)[0]:
        if hi2[m]>lo2[m] and hiF[lo2[m]:hi2[m]].any(): near[m]=True
        nx=np.arange(m+1,j2[m])
        if len(nx) and hiF[nx[(ts[nx]-ts[m])>=0.2]].any(): near[m]=True
    S=forced|(cand&near)
    if os.environ.get('EST_INIT'): S=np.load(os.environ['EST_INIT'])==2
    A=np.full((3,3),0.05); np.fill_diagonal(A,0.3)
    C=np.full(3,6.0); Gm=np.full(3,0.75)
    PV=np.interp(PE[:-1],[0,30,600,900],[0.2,0.2,1,1]).astype(np.float64)
    mu=0.4; rv=np.full(14,1/2.8); pi=np.bincount(lab[S],minlength=3)+1.0; pi/=pi.sum()
    D0=np.bincount(cw[dayg]*NB+cb[dayg],minlength=NW*NB).reshape(NW,NB).astype(float)
    cnt=np.zeros((3,NW,NB)); np.add.at(cnt,(lab,widc,bidc),1.0)
    mw=(cnt.sum((0,2))+1)/ (D0.sum(1)+1)
    a=np.full((3,NB),0.3/3); h=np.full(NB,0.05)
    lamu=np.zeros(n); lams=np.zeros(n); phic=np.zeros(n); phig=np.zeros(T); U=np.zeros(T)
    acc=[]; pk=np.where(forced,1.0,S.astype(float))
    for it in range(ar.iters):
        Fs=1-(1+480/C)**(-Gm)
        # freq densities
        fs=np.bincount(bs[hiF],weights=pk[hiF],minlength=25)+0.5; fs=fs/fs.sum()/0.1
        fsk=np.where(hiF,fs[bs],0.0)
        fnk=np.zeros(n)
        for i in range(3):
            mm=(lab==i); fh=np.bincount(bns[mm],weights=1-pk[mm],minlength=76).astype(float)+0.2; fh=fh/fh.sum()/0.1
            fnk[lab==i]=fh[bns[lab==i]]
        fnk[fr>9.005]=0.0
        build_phi(T,ts,S,PE,PV,phig,phic)
        compute_state(ts,lab,S,widc,bidc,lo,hi,lo2,hi2,mw,a,h,A,pi,C,Gm,Fs,mu,rv,lamu,lams)
        build_U(T,ts,lab,S,dayg,cw,cb,mw,a,A,pi,C,Gm,Fs,U)
        if it>=3:
            sweep(T,ts,lab,cand,S,lamu,lams,phic,phig,U,dayg,PE,PV,A,pi,C,Gm,Fs,mu,rv,fsk,fnk,it+7,pk)
            build_phi(T,ts,S,PE,PV,phig,phic)
            compute_state(ts,lab,S,widc,bidc,lo,hi,lo2,hi2,mw,a,h,A,pi,C,Gm,Fs,mu,rv,lamu,lams)
            build_U(T,ts,lab,S,dayg,cw,cb,mw,a,A,pi,C,Gm,Fs,U)
        Nbg,Nimm,R,H,RH,Nrel,resp=estep(ts,lab,S,widc,bidc,lo,hi,lo2,hi2,mw,a,h,A,pi,C,Gm,Fs,mu,rv,lamu,lams,NW,NB)
        S1,D,Eb,Nb,Gs=comp_stats(T,ts,lab,S,dayg,cw,cb,phig,U,pi,C,Gm,Fs,PE,NW,NB)
        nlab=np.bincount(lab,minlength=3)
        if it>=ar.burn:
            acc.append((A.copy(),resp/nlab,S.mean()))
        # M-step
        A=R/np.maximum(Gs,1e-9)[None,:]
        if os.environ.get('EST_KERN'):
            kk=json.load(open(os.environ['EST_KERN'])); C[:]=kk['c']; Gm[:]=kk['gam']
        else:
            Ex=kern_expo(T,ts,lab,S,dayg,phig,pi)
            for j in range(3): C[j],Gm[j]=fit_kernel(H[j],C[j],Gm[j],Ex[j])
        ns=S.sum(); mu=min(Nrel/max(ns,1),0.95)
        rv=(RH+0.1)/ (RH.sum()+1.4)/0.2
        pi=np.bincount(lab[S],minlength=3)+0.5; pi=pi/pi.sum()
        Nb_=Nbg.sum(0)
        for _ in range(5):
            den=(a[:,None,:]*S1[None]).sum((0,2))+(h[None,:]*D).sum(1)
            mw=(Nb_.sum(1)+Nimm.sum(1))/np.maximum(den,1e-12)
            a=Nbg.sum(1)/np.maximum((mw[:,None]*S1).sum(0),1e-12)[None,:]
            h=Nimm.sum(0)/np.maximum((mw[:,None]*D).sum(0),1e-12)
        sc=a.mean(); a/=sc; h/=sc; mw*=sc
        pv=Nb/np.maximum(Eb,1e-12)
        PV=iso_inc(pv,Eb); PV=np.clip(PV/max(PV[-1],1e-6),1e-3,1.0); PV[PE[:-1]<30]=np.minimum(PV[PE[:-1]<30],0.35); PV=np.maximum.accumulate(PV)
        if os.environ.get('EST_DEBUG'):
            print(it,round(S.mean(),4),np.round(A,3).tolist(),np.round(resp/nlab,3),round(mu,3),np.round(C,1),np.round(Gm,2),np.round(PV,2),flush=True)
    if os.environ.get('EST_LL'):
        ll=float(np.sum(np.log(np.where(S,lams,phic*lamu))))-float(np.sum(phig*U*dayg))-float((h[None,:]*D*mw[:,None]).sum())-mu*S.sum()
        json.dump(dict(ll=ll,npar=int((D.sum(1)>0).sum()),n=int(n)),open(os.environ['EST_LL'],'w'))
    if os.environ.get('EST_DUMPS'): np.save(os.environ['EST_DUMPS'],S)
    Am=np.mean([x[0] for x in acc],0); rf=np.mean([x[1] for x in acc],0); al=float(np.mean([x[2] for x in acc]))
    out=dict(response_matrix=np.maximum(Am,0).tolist(),response_fraction=np.clip(rf,0,1).tolist(),alarm_share=min(max(al,0),1))
    with open(ar.output,'w') as f: json.dump(out,f)
if __name__=='__main__':
    main()
