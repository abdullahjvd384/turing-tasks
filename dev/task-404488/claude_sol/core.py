import numpy as np, pandas as pd, json, argparse, os, sys
from scipy.optimize import minimize
from scipy.signal import fftconvolve
ap=argparse.ArgumentParser();ap.add_argument('--data-dir');ap.add_argument('--output');a=ap.parse_args()
x=pd.read_csv(a.data_dir+'/trades.csv');t=x.time.values.astype(float);I=x.instrument.values.astype(int)
rec=pd.read_csv(a.data_dir+'/record.csv');T0=float(rec.start[0]);T1=float(rec.end[0])
LAGC=float(os.environ.get("LAGCUT",2.05));N=len(t);W=600.05;D0=0.0495
# candidate pairs
lo=np.searchsorted(t,t-W-0.002,'left')
cnt=np.arange(N)-lo;tot=cnt.sum()
ch=np.repeat(np.arange(N),cnt);pa=np.arange(tot)-np.repeat(np.cumsum(cnt)-cnt,cnt)+np.repeat(lo,cnt)
s=t[ch]-t[pa];ok=s>0;ch,pa,s=ch[ok],pa[ok],s[ok]
bm=(s>=0.009)&(s<=2.002)&True  # burst candidates
em=s>=D0
nb=20;bed=np.linspace(0.009,2.002,nb+1);bi=np.clip(np.searchsorted(bed,s,'right')-1,0,nb-1)
f=np.ones(nb)/(bed[-1]-bed[0])
c=np.full(3,8.);g=np.full(3,.6);B=np.full((3,3),.1);M=np.full((3,3),.1)+np.eye(3)*.5
def gden(j,u,c,g):
    v=np.clip(u-.05,0,600);nr=c/g*(1-(1+600/c)**-g);return np.where((u>=D0)&(u<=W+.002),(1+v/c)**(-1-g)/nr,0)
def Gcdf(u,c,g):
    v=np.clip(u-.05,0,600);return (1-(1+v/c)**-g)/(1-(1+600/c)**-g)
# mu by smoothing
import os;bw=float(os.environ.get("BW",3600));grid=np.arange(T0,T1+60,60.)
def smooth(w,i):
    h,_=np.histogram(t[I==i],np.r_[grid,grid[-1]+60],weights=w[I==i])
    lg=np.arange(-4*bw,4*bw+1,60);k=np.exp(-0.5*(lg/bw)**2);k[np.abs(lg)<float(os.environ.get('HOLE',0))]=0
    num=fftconvolve(h,k,'same');den=fftconvolve(np.ones_like(h),k,'same')*60
    return num/den
def softlive(rb_):
    from collections import defaultdict
    par=defaultdict(dict);msk=rb_>1e-4
    for c_,p_,v_ in zip(ch[msk],pa[msk],rb_[msk]): par[c_][p_]=v_
    ST=[None]*N
    for j in range(N):
        pj=par.get(j,{});q=1.0;ts=[];qs=[];k=j+1
        while k<N and t[k]-t[j]<W and q>1e-4:
            if I[k]==I[j]:
                pk=par.get(k,{})
                ps=pk.get(j,0.)+sum(v*pk.get(pp,0.)/max(pprim[pp],1e-6) for pp,v in pj.items())
                q*=min(max(ps,0.),1.);ts.append(t[k]+.05);qs.append(q)
            k+=1
        ST[j]=(np.array(ts),np.r_[1.,qs])
    w=np.ones(len(ch));po=np.argsort(pa,kind='stable');pb_=np.searchsorted(pa[po],np.arange(N+1))
    for j in range(N):
        ts,qs=ST[j]
        if len(ts)==0: continue
        sl=po[pb_[j]:pb_[j+1]]
        w[sl]=qs[np.searchsorted(ts,t[ch[sl]],'right')]
    return w
SL=None
pprim=np.ones(N);dec=np.arange(N);wexo=np.full(N,.5)
mu=np.zeros((3,len(grid)))
for i in range(3): mu[i]=smooth(np.ones(N)*.5,i)
for it in range(int(os.environ.get("IT",60))):
    # liveness end per trade
    end=np.full(N,np.inf)
    for j in range(3):
        idx=np.where(I==j)[0]
        for q in range(len(idx)):
            k=idx[q];r=q+1
            while r<len(idx) and t[idx[r]]-t[k]<W+1:
                if dec[idx[r]]!=dec[k]: end[k]=t[idx[r]]+.05;break
                r+=1
    live=np.minimum(end,T1)-t
    alive=em&(t[ch]<end[pa]-1e-9)
    if os.environ.get('SOFTL')=='1' and it>=int(os.environ.get("IT",60))-10:
        if SL is None or it%3==0: SL=softlive(rb) if it>0 else None
        if SL is not None: alive=em*SL
    jp=I[pa];ic=I[ch]
    re=np.where(alive,B[ic,jp]*gden(None,s,c[jp],g[jp]),0)
    rb=np.where(bm,M[ic,jp]*f[bi]*pprim[pa],0)
    rx=mu[I,np.clip(((t-T0)/60).astype(int),0,len(grid)-1)]
    totr=rx+np.bincount(ch,re,N)+np.bincount(ch,rb,N)
    LLa=np.log(np.maximum(totr,1e-300)).sum();MUS=mu.sum()*60
    re/=totr[ch];rb/=totr[ch];rx=rx/totr
    pprim=1-np.bincount(ch,rb,N)
    for i in range(3): mu[i]=smooth(rx,i)
    # M step
    pn=np.zeros(3)
    for j in range(3): pn[j]=pprim[I==j].sum()
    Mn=np.zeros((3,3));np.add.at(Mn,(ic,jp),rb);M=Mn/pn[None,:]
    fh=np.bincount(bi,rb,nb);f=fh/fh.sum()/np.diff(bed)
    En=np.zeros((3,3));np.add.at(En,(ic,jp),re);El=np.zeros((3,3));np.add.at(El,(ic,jp),re*(s>LAGC))
    for j in range(3):
        sel=(jp==j)&(re>0)&(s>LAGC);w=re[sel].copy();u=s[sel];Lj=live[I==j]
        def nll(p):
            cc,gg=p;nr=cc/gg*(1-(1+600/cc)**-gg)
            return -(w*(-(1+gg)*np.log1p(np.clip(u-.05,0,600)/cc))).sum()+w.sum()*np.log(nr)+B[:,j].sum()*np.clip(Gcdf(Lj,cc,gg)-Gcdf(LAGC,cc,gg),0,None).sum()-w.sum()
        rr=minimize(nll,[c[j],g[j]],bounds=[(2,20),(.4,.9)],method='L-BFGS-B');c[j],g[j]=rr.x
        B[:,j]=El[:,j]/np.clip(Gcdf(Lj,c[j],g[j])-Gcdf(LAGC,c[j],g[j]),0,None).sum()
    # decisions: hard assign further trades to best primary
    dec=np.arange(N)
    best=np.full(N,-1);bv=np.zeros(N)
    o=np.lexsort((rb,ch));chs=ch[o];rbs=rb[o];pas=pa[o]
    last=np.r_[chs[1:]!=chs[:-1],True]
    for n_,p_,v_ in zip(chs[last],pas[last],rbs[last]):
        if v_>0.5: best[n_]=p_
    for n_ in range(N):
        if best[n_]>=0: dec[n_]=dec[best[n_]]
    wexo=rx
A=(np.eye(3)+M)@B
for j in range(3):
    if B[:,j].sum()<0.08: c[j]=9.;g[j]=0.6
# endogenous: evoked primaries plus further inheriting
pendo=np.bincount(ch,re,N)
fur=np.bincount(ch,rb*0,N)
endo=pendo+np.bincount(ch,rb*pendo[pa],N)
from collections import defaultdict
par=defaultdict(dict)
for c_,p_,v_ in zip(ch[rb>1e-4],pa[rb>1e-4],rb[rb>1e-4]): par[c_][p_]=v_
ab=np.zeros(N)
for j in range(N):
    pj=par.get(j,{});q=1.0;acc=0.0;k=j+1
    while k<N and t[k]-t[j]<W and q>1e-4:
        if I[k]==I[j]:
            pk=par.get(k,{})
            ps=pk.get(j,0.)+sum(v*pk.get(pp,0.)/max(pprim[pp],1e-6) for pp,v in pj.items())
            ps=min(max(ps,0.),1.)
            acc+=q*(1-ps)*(1-Gcdf(t[k]+.05-t[j],c[I[j]],g[I[j]]));q*=ps
        k+=1
    ab[j]=acc
if os.environ.get("SOFTB","1")!="0":
    for j in range(3):
        if B[:,j].sum()>=0.08:
            m=I==j;B[:,j]=El[:,j]/np.clip(1-ab[m]-Gcdf(LAGC,c[j],g[j]),1e-9,None).sum()
    A=(np.eye(3)+M)@B
if os.environ.get('FINALSL','1')=='1':
    SLf=softlive(rb)
    re2=np.where(em,B[ic,jp]*gden(None,s,c[jp],g[jp])*SLf,0)
    tot2=rx*totr+np.bincount(ch,re2,N)+np.bincount(ch,rb*totr[ch],N)
    pendo=np.bincount(ch,re2,N)/tot2
    endo=pendo+np.bincount(ch,rb*pendo[pa],N)
if os.environ.get('SOFTK','1')=='1':
    from collections import defaultdict
    par=defaultdict(dict);msk=rb>1e-4
    for c_,p_,v_ in zip(ch[msk],pa[msk],rb[msk]): par[c_][p_]=v_
    ED=[];EM=[];EO=[]
    for j in range(N):
        pj=par.get(j,{});q=1.0;k=j+1
        while k<N and t[k]-t[j]<W and q>1e-4:
            if I[k]==I[j]:
                pk=par.get(k,{})
                ps=pk.get(j,0.)+sum(v*pk.get(pp,0.)/max(pprim[pp],1e-6) for pp,v in pj.items())
                ps=min(max(ps,0.),1.)
                ED.append(t[k]+.05-t[j]);EM.append(q*(1-ps));EO.append(j);q*=ps
            k+=1
        ED.append(min(W+1,T1-t[j]));EM.append(q);EO.append(j)
    ED=np.array(ED);EM=np.array(EM);EO=np.array(EO);EI=I[EO]
    for j in range(3):
        if B[:,j].sum()<0.08: continue
        sel=(jp==j)&(re>0)&(s>LAGC);w=re[sel];u=s[sel];mj=EI==j;d=ED[mj];mm=EM[mj]
        def nll(p):
            cc,gg=p;nr=cc/gg*(1-(1+600/cc)**-gg)
            Bs=w.sum()/max((mm*np.clip(Gcdf(d,cc,gg)-Gcdf(LAGC,cc,gg),0,None)).sum(),1e-9)
            return -(w*(-(1+gg)*np.log1p(np.clip(u-.05,0,600)/cc))).sum()+w.sum()*np.log(nr)+w.sum()*np.log(max((mm*np.clip(Gcdf(d,cc,gg)-Gcdf(LAGC,cc,gg),0,None)).sum(),1e-9))
        rr=minimize(nll,[c[j],min(g[j],.85)],bounds=[(2,20),(.4,.9)],method='L-BFGS-B');c[j],g[j]=rr.x
        B[:,j]=El[:,j]/max((mm*np.clip(Gcdf(d,c[j],g[j])-Gcdf(LAGC,c[j],g[j]),0,None)).sum(),1e-9)
    A=(np.eye(3)+M)@B
    ab=np.bincount(EO,EM*(1-Gcdf(ED,c[EI],g[EI]))*(ED<T1-t[EO]+1e-9)*(ED<=W),N)
if os.environ.get('SAMP','1')=='1':
    rng=np.random.default_rng(0);msk=rb>1e-4
    cc_=ch[msk];pp_=pa[msk];vv_=rb[msk]
    o_=np.argsort(cc_,kind='stable');cc_,pp_,vv_=cc_[o_],pp_[o_],vv_[o_]
    st_=np.searchsorted(cc_,np.arange(N+1))
    cum_=np.cumsum(vv_);base_=np.r_[0,cum_][st_[:-1]]
    tot_=np.r_[0,cum_][st_[1:]]-base_
    abS=np.zeros(N);NS=30;pnS=np.zeros(N);gd_=gden(None,s,c[jp],g[jp])*B[ic,jp]*em;xr_=rx*totr;br_=np.bincount(ch,rb*totr[ch],N)
    idxs=[np.where(I==j)[0] for j in range(3)]
    for _ in range(NS):
        u=rng.random(N);hit=u<tot_
        tgt=base_+u*1.0
        pos=np.searchsorted(cum_,tgt,'right')
        par_=np.full(N,-1);hh=np.where(hit)[0]
        par_[hh]=pp_[np.minimum(pos[hh],len(pp_)-1)]
        root=np.arange(N);ok=par_>=0
        root[ok]=par_[ok];root=root[root]
        eF=np.full(N,np.inf)
        for j in range(3):
            ix=idxs[j];r=root[ix];chg=np.r_[r[1:]!=r[:-1],True]
            cp=np.where(chg)[0];nxt=cp[np.searchsorted(cp,np.arange(len(ix)))]+1
            has=nxt<len(ix);e=np.full(len(ix),np.inf)
            e[has]=t[ix[nxt[has]]]+.05
            fin=has&(e<=T1);eF[ix]=e
            abS[ix]+=np.where(fin,1-Gcdf(np.where(fin,e,0)-t[ix],c[j],g[j]),0)
        r2=gd_*(t[ch]<eF[pa]-1e-9);er2=np.bincount(ch,r2,N);pnS+=er2/(xr_+er2+br_)
    ab=abS/NS
    if os.environ.get('SAMPE','0')=='1':
        pendo=pnS/NS;endo=pendo+np.bincount(ch,rb*pendo[pa],N)
if os.environ.get('DUMP'): np.savez(os.environ['DUMP'],ch=ch,pa=pa,rb=rb,pprim=pprim)
comp=MUS+sum(B[:,j].sum()*np.clip(Gcdf(live[I==j],c[j],g[j]),0,None).sum() for j in range(3))+(M*pn[None,:]).sum()
print('LL',LLa-comp,file=sys.stderr)
out=dict(branching_matrix=np.maximum(A,0).tolist(),endogenous_fraction=[float(np.clip(endo[I==i].mean(),0,1)) for i in range(3)],abandoned_share=[float(np.clip(ab[I==i].mean(),0,1)) for i in range(3)])
json.dump(out,open(a.output,'w'))
import sys;print(out,c,g,B.round(3).tolist(),M.round(3).tolist(),file=sys.stderr)
