import argparse, json, os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.special import softmax


def basis(x):
    degree=3
    internal=np.arange(2,21,2,dtype=float)
    knots=np.r_[np.zeros(degree+1),internal,np.full(degree+1,21.)]
    return BSpline(knots,np.eye(len(knots)-degree-1),degree)(x)


def build_kernel():
    # Gaussian integration of the tent-shaped probability of a failure on a day.
    nodes,weights=np.polynomial.legendre.leggauss(8)
    k=np.zeros((22,basis([0]).shape[1]))
    integ=np.zeros(k.shape[1])
    for j in range(21):
        x=(nodes+1)/2+j; b=basis(x)
        integ+=weights@b/2
        k[j]+=(weights*(j+1-x)/2)@b
        k[j+1]+=(weights*(x-j)/2)@b
    return k,integ


def estimate(path):
    df=pd.read_csv(path+'/claims.csv')
    with open(path+'/portal.json') as f: port=json.load(f)
    S,T,TB=[port[x] for x in ('portal_start_day','export_day','last_checkout_day')]
    stays,si=np.unique(df[['check_in','check_out']].to_numpy(),axis=0,return_inverse=True)
    a,b=stays.T; ns=len(stays); nf=TB+23; ne=TB+1
    fs=df.failure.to_numpy(); ds=(df.claim-df.failure).to_numpy()
    counts=np.zeros((ns,nf)); np.add.at(counts,(si,fs),1.)
    count_stay=np.bincount(si,minlength=ns).astype(float)
    count_delay=np.bincount(ds,minlength=15).astype(float)
    exposure_days=np.arange(ne); fail_days=np.arange(nf)
    valid=(exposure_days[None,:]>=a[:,None])&(exposure_days[None,:]<=b[:,None])
    first=valid&(exposure_days[None,:]==a[:,None]);last=valid&(exposure_days[None,:]==b[:,None])
    # l=0,1,2..,21: kernel for failure-day minus exposure-day.
    diff=fail_days[None,:]-exposure_days[:,None]
    kid=np.clip(diff,0,21); kvalid=(diff>=0)&(diff<=21)
    portal_mask=((fail_days[:,None]+np.arange(15)[None,:]>=S)&(fail_days[:,None]+np.arange(15)[None,:]<=T)).astype(float)
    B,integ=build_kernel(); dim=len(integ)
    # Intensity: smooth daily log-growth, with quadratic curvature penalty.
    # Log-risk on first, last day relative to ordinary day.
    npar=ne+2+dim+15
    def objective(z):
        loge=z[:ne]; edge=z[ne:ne+2]; coeff=np.exp(np.clip(z[ne+2:ne+2+dim],-15,15)); delay=softmax(z[-15:]);
        kval=B@coeff/(integ@coeff)
        K=kval[kid]*kvalid
        W=valid*np.exp(loge[None,:]+edge[0]*first+edge[1]*last)
        P=W@K
        q=portal_mask@delay
        Z=np.maximum(P@q,1e-290)
        Pclip=np.maximum(P,1e-290)
        loss=-(np.sum(counts*np.log(Pclip))+count_delay@np.log(np.maximum(delay,1e-290))-count_stay@np.log(Z))
        R=counts/Pclip-count_stay[:,None]*q[None,:]/Z[:,None]
        dW=R@K.T
        dloge=(dW*W).sum(axis=0)
        dedge=np.array([np.sum(dW*W*first),np.sum(dW*W*last)])
        dK=W.T@R
        dk=np.bincount(kid[kvalid].ravel(),weights=dK[kvalid].ravel(),minlength=22)
        dc=(dk@B-kval@dk*integ)/(integ@coeff)
        dcoeff=dc*coeff
        dd=count_delay-delay*(np.sum((count_stay/Z)[:,None]*(P@portal_mask),axis=0))
        dd=dd-delay*np.sum(dd)
        # Penalize rapid changes in daily log growth; bound physically plausible slopes softly.
        growth=np.diff(loge); dg=np.diff(growth)
        loss+=90*np.sum(dg**2)+np.sum(30*np.maximum(growth-.29,0)**2+30*np.maximum(-.1-growth,0)**2)
        gg=180*dg
        grad_e=-dloge.copy();grad_e[:-2]+=gg;grad_e[1:-1]-=2*gg;grad_e[2:]+=gg
        g_bound=60*(np.maximum(growth-.29,0)-np.maximum(-.1-growth,0));grad_e[:-1]-=g_bound;grad_e[1:]+=g_bound
        # Penalize excessive wiggles in spline coefficients relative to their mean.
        den=coeff/(integ@coeff); sd=np.diff(den,2)
        strength=0.9
        loss+=strength*np.sum(sd**2)
        gden=np.zeros(dim);gden[:-2]+=2*strength*sd;gden[1:-1]-=4*strength*sd;gden[2:]+=2*strength*sd
        dcoeff+=coeff*(gden/(integ@coeff)-np.dot(gden,den)*integ/(integ@coeff))
        gradient=np.r_[grad_e,-dedge,-dcoeff,-dd]
        return loss,gradient
    # suppress BLAS thread overhead in caller environment
    best=None
    for t in range(2):
        z=np.zeros(npar)
        z[:ne]=.075*np.arange(ne)
        z[ne:ne+2]=[-.3,-.3]
        center=np.arange(dim)*21/(dim-1)
        z[ne+2:ne+2+dim]=np.log(.015+np.exp(-.5*((center-(7 if t==0 else 12))/4.5)**2))
        z[-15:]=np.log(count_delay+0.3)
        res=minimize(objective,z,jac=True,method='L-BFGS-B',options={'maxiter':600,'ftol':2e-10,'maxls':25})
        if best is None or res.fun<best.fun:best=res
    coeff=np.exp(best.x[ne+2:ne+2+dim]); gx=np.linspace(0,21,2101); fx=basis(gx)@coeff
    cdf=np.r_[0,np.cumsum((fx[:-1]+fx[1:])*.005)]; cdf/=cdf[-1]
    return dict(median=float(np.interp(.5,cdf,gx)),q95=float(np.interp(.95,cdf,gx))),best

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    result,_=estimate(a.data_dir)
    with open(a.output,'w') as f:json.dump(result,f)
