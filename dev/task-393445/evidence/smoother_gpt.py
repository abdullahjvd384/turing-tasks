"""Task 393445 copy (negative control smoother_w*): unchanged from #393474's port below, except that estimate()
returns this task's output contract (response_matrix, salience_variance, and latency_exponent = 0, since the
smoother has no salience-latency coupling). Its delay kernel has no 0.5-s minimum latency (generic method).

GPT-6's own estimator for the sibling task #392739 (pooled nonparametric smoother of the level), as ported
in dev/shared/smoother_core.py and adapted for #393534 (calls.csv, each calendar day one session, no outages,
a 24-h daily grid in the diagnostic, kernel scale in the stated [2, 20] s), with only two changes for this task:
the tail exponent in the stated [0.7, 1.5], and a salience variance read off the fitted EM responsibilities
(sum over calls l of (sum_c r_cl)^2 - sum_c r_cl^2, the expected number of ordered response pairs of l under
independent parent choices, over sum_l m_l^2, minus 1). Optional --smooth fixes the smoothing
width (Gaussian sd in 120-s bins) and --prior the ridge prior instead of the diagnostic's choice.
Negative control (smoother_*).
"""
import argparse, json, time, os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from numba import njit

@njit
def kernel(s,c,g):
    z=(1.+s/c)**(-g)
    norm=1.-(1.+600./c)**(-g)
    return (g/c)*(1.+s/c)**(-1.-g)/norm

@njit
def cumkernel(s,c,g):
    if s<=0.: return 0.
    if s>=600.: return 1.
    return (1.-(1.+s/c)**(-g))/(1.-(1.+600./c)**(-g))

@njit
def evaluate(t, ch, dayid, safe_idx, base, A, cc, gg, winstart, winend, win_day, getposterior):
    total=0.
    posts=np.zeros(len(safe_idx))
    for k in range(len(safe_idx)):
        n=safe_idx[k]; i=ch[n]
        intens=base[k]; trig=0.
        p=n-1
        while p>=0 and t[n]-t[p]<600.:
            if dayid[p]!=dayid[n]: break
            j=ch[p]
            v=A[i,j]*kernel(t[n]-t[p],cc[j],gg[j])
            intens+=v; trig+=v
            p-=1
        total+=np.log(max(intens,1.e-15))
        if getposterior: posts[k]=base[k]/max(intens,1.e-15)
    if not getposterior:
        for w in range(len(winstart)):
            lo=winstart[w]; hi=winend[w]; d=win_day[w]
            # only nearby events can contribute; binary search within global sorted times
            left=np.searchsorted(t,lo-600.)
            right=np.searchsorted(t,hi)
            for n in range(left,right):
                if dayid[n]!=d: continue
                a=max(0.,lo-t[n]); b=min(600.,hi-t[n])
                if b>a:
                    j=ch[n]
                    total-=np.sum(A[:,j])*(cumkernel(b,cc[j],gg[j])-cumkernel(a,cc[j],gg[j]))
    return -total,posts

@njit
def density_and_derivatives(s,c,g):
    h=np.log1p(s/c); H=np.log1p(600./c)
    q=np.exp(-g*h); Q=np.exp(-g*H); N=1.-Q
    v=(g/c)*np.exp(-(1.+g)*h)/N
    Nc=-g*600.*Q/(c*(c+600.))
    Ng=H*Q
    vc=v*(-1./c+(1.+g)*s/(c*(c+s))-Nc/N)
    vg=v*(1./g-h-Ng/N)
    return v,vc,vg

@njit
def distribution_and_derivatives(s,c,g):
    if s<=0.: return 0.,0.,0.
    if s>=600.: return 1.,0.,0.
    h=np.log1p(s/c); H=np.log1p(600./c)
    q=np.exp(-g*h); Q=np.exp(-g*H); N=1.-Q
    Nc=-g*600.*Q/(c*(c+600.)); Ng=H*Q
    qc=q*g*s/(c*(c+s))
    F=(1.-q)/N
    Fc=-qc/N-F*Nc/N
    Fg=q*h/N-F*Ng/N
    return F,Fc,Fg

@njit
def objective_gradient(t,ch,dayid,safe_idx,base,A,cc,gg,winstart,winend,win_day):
    total=0.
    grad=np.zeros(15)
    for k in range(len(safe_idx)):
        n=safe_idx[k]; i=ch[n]; intens=base[k]
        sums=np.zeros(3); derivc=np.zeros(3); derivg=np.zeros(3)
        p=n-1
        while p>=0 and t[n]-t[p]<600.:
            if dayid[p]!=dayid[n]: break
            j=ch[p]
            v,vc,vg=density_and_derivatives(t[n]-t[p],cc[j],gg[j])
            sums[j]+=v; derivc[j]+=vc; derivg[j]+=vg
            p-=1
        for j in range(3): intens+=A[i,j]*sums[j]
        total-=np.log(max(intens,1.e-15))
        for j in range(3):
            grad[i*3+j]-=sums[j]/intens
            grad[9+j]-=A[i,j]*derivc[j]/intens
            grad[12+j]-=A[i,j]*derivg[j]/intens
    for w in range(len(winstart)):
        lo=winstart[w]; hi=winend[w]; d=win_day[w]
        left=np.searchsorted(t,lo-600.); right=np.searchsorted(t,hi)
        for n in range(left,right):
            if dayid[n]!=d: continue
            a=max(0.,lo-t[n]); b=min(600.,hi-t[n])
            if b>a:
                j=ch[n]; Fb,Fbc,Fbg=distribution_and_derivatives(b,cc[j],gg[j])
                Fa,Fac,Fag=distribution_and_derivatives(a,cc[j],gg[j])
                mass=Fb-Fa; dc=Fbc-Fac; dg=Fbg-Fag
                colsum=A[0,j]+A[1,j]+A[2,j]
                total+=colsum*mass
                for i in range(3): grad[3*i+j]+=mass
                grad[9+j]+=colsum*dc; grad[12+j]+=colsum*dg
    return total,grad

def windows(days,outages):
    begins=[]; ends=[]; ids=[]
    for d,r in days.iterrows():
        breaks=[(r.open,r.open)]+[(x.start,x.end) for _,x in outages.iterrows() if x.start>=r.open and x.start<r.close]+[(r.close,r.close)]
        for v in range(len(breaks)-1):
            a=breaks[v][1]+600.; b=breaks[v+1][0]
            if b>a: begins.append(a); ends.append(b); ids.append(d)
    return np.array(begins),np.array(ends),np.array(ids,dtype=np.int32)

def baseline_fit(t, ch, dayid, safeidx, weight, days, ws, we, wd, binwidth=120., smooth=3., prior=2.):
    length=days.close.iloc[0]-days.open.iloc[0]
    nb=int(np.ceil(length/binwidth))
    expo=np.zeros((len(days),nb)); count=np.zeros((len(days),nb,3))
    for a,b,d in zip(ws,we,wd):
        left=max(0,int((a-days.open.iloc[d])//binwidth)); right=min(nb-1,int((b-days.open.iloc[d])//binwidth))
        for k in range(left,right+1):
            expo[d,k]+=max(0.,min(b,days.open.iloc[d]+(k+1)*binwidth)-max(a,days.open.iloc[d]+k*binwidth))
    for n,p in zip(safeidx,weight):
        d=dayid[n]; k=min(nb-1,max(0,int((t[n]-days.open.iloc[d])//binwidth)))
        count[d,k,ch[n]]+=p
    # shape with local shared level fit. Normalize level to a mean close to unity.
    shape=gaussian_filter1d(count.sum(axis=0),5.,axis=0,mode='nearest')/(gaussian_filter1d(expo.sum(axis=0),5.,mode='nearest')[:,None]+1.e-8)
    shape=np.maximum(shape,0.0001)
    level=np.ones((len(days),nb))
    for rep in range(7):
        rate=np.sum(shape,axis=1)
        # ridge denominator keeps estimates near 1 when contact exposure is small
        observed=count.sum(axis=2)
        expected=expo*rate[None,:]
        level=(gaussian_filter1d(observed,smooth,axis=1,mode='nearest')+prior)/(gaussian_filter1d(expected,smooth,axis=1,mode='nearest')+prior)
        level=np.maximum(.15,np.minimum(level,5.))
        denom=gaussian_filter1d((expo*level).sum(axis=0),5.,mode='nearest')
        shape=gaussian_filter1d(count.sum(axis=0),5.,axis=0,mode='nearest')/(denom[:,None]+1.e-8)
        shape=np.maximum(shape,0.0001)
    inds=np.minimum(nb-1,np.maximum(0,((t[safeidx]-days.open.to_numpy()[dayid[safeidx]])/binwidth).astype(int)))
    # linearly interpolate baseline bins rather than discontinuities
    rel=(t[safeidx]-days.open.to_numpy()[dayid[safeidx]])/binwidth-.5
    k0=np.clip(np.floor(rel).astype(int),0,nb-1); k1=np.clip(k0+1,0,nb-1)
    f=np.clip(rel-k0,0,1)
    vals=level[dayid[safeidx],k0]*(1-f)+level[dayid[safeidx],k1]*f
    vals*=shape[k0,ch[safeidx]]*(1-f)+shape[k1,ch[safeidx]]*f
    return np.maximum(vals,1.e-5),shape,level

def demand_diagnostic(t,ch,days,outages):
    # Covariance at 2 and 15 minutes of different channels, after removal
    # of the common time-of-day mean. Exclude outage-overlapping bins.
    nb=1440; B=60.
    counts=np.zeros((len(days),nb,3)); valid=np.ones((len(days),nb),dtype=np.bool_)
    opens=days.open.to_numpy()
    dayid=np.searchsorted(opens,t,side='right')-1
    bins=np.clip(((t-opens[dayid])/B).astype(np.int32),0,nb-1)
    np.add.at(counts,(dayid,bins,ch),1.)
    for _,o in outages.iterrows():
        d=np.searchsorted(opens,o.start,side='right')-1
        if d>=0 and o.start<days.close.iloc[d]:
            a=max(0,int((o.start-opens[d])//B)); b=min(nb,int(np.ceil((o.end-opens[d])/B)))
            valid[d,a:b]=False
    means=(counts*valid[:,:,None]).sum(axis=0)/np.maximum(valid.sum(axis=0)[:,None],1)
    residual=counts-means[None,:,:]
    values=[]
    for lag in (2,15):
        v=valid[:,:-lag]&valid[:,lag:]
        cov=np.einsum('dki,dkj,dk->ij',residual[:,:-lag],residual[:,lag:],v)/(v.sum()+1.e-8)
        values.append((cov.sum()-np.trace(cov))/6.)
    # Normalize for different contact volumes.
    perchannel=counts[valid].mean(axis=0)
    scale=np.mean(perchannel)**2
    c2,c15=np.array(values)/max(scale,.05)
    prior=float(np.clip(2.-9.*(c2-.20),.2,2.))
    smooth=2. if c2>.35 and c15<.12 else 3.
    return prior,smooth,(float(c2),float(c15))

FIX_SMOOTH = None
FIX_PRIOR = 2.


def run(datadir, override=False):
    rec=pd.read_csv(datadir+'/record.csv'); t0=float(rec.start.iloc[0]); t1=float(rec.end.iloc[0])
    nd=int(round((t1-t0)/86400.)); days=pd.DataFrame({'open':t0+86400.*np.arange(nd),'close':t0+86400.*(np.arange(nd)+1)})
    outs=pd.DataFrame({'start':pd.Series(dtype=float),'end':pd.Series(dtype=float)}); contacts=pd.read_csv(datadir+'/calls.csv')
    t=contacts.time.to_numpy(dtype=np.float64); ch=contacts.species.to_numpy(dtype=np.int32)
    dayid=np.searchsorted(days.open.to_numpy(),t,side='right').astype(np.int32)-1
    ws,we,wd=windows(days,outs)
    prior,smooth,cov=demand_diagnostic(t,ch,days,outs)
    if override:
        prior=2.; smooth=3.
    if FIX_SMOOTH is not None:
        smooth=FIX_SMOOTH; prior=FIX_PRIOR
    print("demand diagnostic",cov,"prior",prior,"smooth",smooth,flush=True)
    safe=np.zeros(len(t),dtype=bool)
    for a,b in zip(ws,we): safe|=(t>=a)&(t<b)
    idx=np.flatnonzero(safe).astype(np.int32)
    base,shape,level=baseline_fit(t,ch,dayid,idx,np.ones(len(idx)),days,ws,we,wd,smooth=smooth,prior=prior)
    A=np.array([[.13,.05,.05],[.05,.14,.05],[.05,.05,.13]])
    cc=np.full(3,12.0); gg=np.full(3,1.0)
    start=time.time()
    for outer in range(30):
        def objective(x):
            mat=x[:9].reshape((3,3)); c=x[9:12]; g=x[12:15]
            val,grad=objective_gradient(t,ch,dayid,idx,base,mat,c,g,ws,we,wd)
            return val,grad
        x=np.r_[A.ravel(),cc,gg]
        res=minimize(objective,x,method='L-BFGS-B',jac=True,bounds=[(0.,.85)]*9+[(2.,20.)]*3+[(.7,1.5)]*3,options={'maxiter':75,'ftol':2.e-9,'maxls':15})
        A=res.x[:9].reshape((3,3)); cc=res.x[9:12]; gg=res.x[12:15]
        _,weight=evaluate(t,ch,dayid,idx,base,A,cc,gg,ws,we,wd,True)
        base,shape,level=baseline_fit(t,ch,dayid,idx,weight,days,ws,we,wd,smooth=smooth,prior=prior)
        print('iter',outer,'A',np.round(A,3).tolist(),'c',np.round(cc,2).tolist(),'g',np.round(gg,2).tolist(),'frac',np.round([np.mean(1-weight[ch[idx]==i]) for i in range(3)],3).tolist(),'time',round(time.time()-start,1),flush=True)
    # The clean windows exclude all missing parents. Their triggered probabilities represent
    # recorded-event shares; adjust the day/time weighting using observed safe events.
    _,weight=evaluate(t,ch,dayid,idx,base,A,cc,gg,ws,we,wd,True)
    fraction=[float(np.clip(np.mean(1-weight[ch[idx]==i]),0,1)) for i in range(3)]
    V=resp_moment(t,ch,dayid,idx,base,A,cc,gg,t1-t0)
    return {'response_matrix':A.tolist(),'response_fraction':fraction,'salience_variance':V}, prior


@njit
def _resp_sums(t,ch,dayid,safe_idx,base,A,cc,gg,S1,S2):
    for k in range(len(safe_idx)):
        n=safe_idx[k]; i=ch[n]
        intens=base[k]
        p=n-1
        while p>=0 and t[n]-t[p]<600.:
            if dayid[p]!=dayid[n]: break
            intens+=A[i,ch[p]]*kernel(t[n]-t[p],cc[ch[p]],gg[ch[p]]); p-=1
        p=n-1
        while p>=0 and t[n]-t[p]<600.:
            if dayid[p]!=dayid[n]: break
            r=A[i,ch[p]]*kernel(t[n]-t[p],cc[ch[p]],gg[ch[p]])/intens
            S1[p]+=r; S2[p]+=r*r; p-=1


def resp_moment(t,ch,dayid,idx,base,A,cc,gg,T):
    S1=np.zeros(len(t)); S2=np.zeros(len(t))
    _resp_sums(t,ch,dayid,idx,base,A,cc,gg,S1,S2)
    m=A.sum(0)[ch]*np.array([cumkernel(T-x,cc[j],gg[j]) for x,j in zip(t,ch)])
    return float(max((S1*S1-S2).sum()/(m*m).sum()-1.0,0.0))


def estimate(datadir, smooth=None):
    global FIX_SMOOTH, FIX_PRIOR
    FIX_SMOOTH=smooth; FIX_PRIOR=2.
    answer,prior=run(datadir)
    if prior<1.5 and FIX_SMOOTH is None:
        other,_=run(datadir,override=True)
        for key in ('response_matrix','response_fraction','salience_variance'):
            answer[key]=(0.9*np.asarray(answer[key])+0.1*np.asarray(other[key])).tolist()
    return {'response_matrix': np.round(np.asarray(answer['response_matrix'], float), 6).tolist(),
            'salience_variance': round(float(answer['salience_variance']), 6), 'latency_exponent': 0.0}

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--data-dir',required=True); parser.add_argument('--output',required=True)
    parser.add_argument('--smooth',type=float,default=None); parser.add_argument('--prior',type=float,default=2.)
    args=parser.parse_args()
    FIX_SMOOTH=args.smooth; FIX_PRIOR=args.prior
    answer,prior=run(args.data_dir)
    if prior<1.5 and FIX_SMOOTH is None:
        other,_=run(args.data_dir,override=True)
        for key in ('response_matrix','response_fraction','salience_variance'):
            answer[key]=(0.9*np.asarray(answer[key])+0.1*np.asarray(other[key])).tolist()
    with open(args.output,'w') as fh: json.dump(answer,fh)
