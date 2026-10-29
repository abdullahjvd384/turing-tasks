import argparse,json,os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve


def get_data(path):
    with open(path+'/surveillance.json') as f: conf=json.load(f)
    cases=pd.read_csv(path+'/cases.csv')
    n=int(conf['days']); m=np.zeros((n,3)); y=np.zeros((n,3))
    for t,a,i in zip(cases.onset,cases.age_group,cases.imported):
        (m if i else y)[min(int(t),n-1),int(a)]+=1
    return conf,m,y


def kernel(A,p,q,lim=100):
    # Expected detected local descendants of a detected immigrant and
    # of the undetected immigrants accompanying each observed immigrant.
    b=(1-p)*q
    from scipy.special import gammainc
    t=np.arange(lim+2,dtype=float)
    F=gammainc(3,t/2); M=6*gammainc(4,t/2)
    g=(t[:lim]+1)*(F[1:lim+1]-F[:lim])-(M[1:lim+1]-M[:lim])
    g[1:]+=(M[1:lim]-M[:lim-1])-(t[1:lim]-1)*(F[1:lim]-F[:lim-1])
    zd=np.zeros((lim,3,3)); zh=np.zeros_like(zd)
    term=g.copy(); power=np.eye(3)
    for k in range(1,30):
        if k>1: term=fftconvolve(term,g)[:lim]
        power=power@A
        cd=p/(1-b)+(1-p/(1-b))*b**k
        ch=(1-p)/(1-b)*(1-b**k)
        zd+=cd*term[:,None,None]*power
        zh+=ch*term[:,None,None]*power
        if np.max(np.abs(term))*np.max(np.abs(power))<1e-12: break
    return zd,zh

def conditional_kernel(A,p,q,lim=110):
    from scipy.special import gammainc
    b=(1-p)*q; d=p+b
    t=np.arange(lim+2,dtype=float)
    F=gammainc(3,t/2); M=6*gammainc(4,t/2)
    g=(t[:lim]+1)*(F[1:lim+1]-F[:lim])-(M[1:lim+1]-M[:lim])
    g[1:]+=(M[1:lim]-M[:lim-1])-(t[1:lim]-1)*(F[1:lim]-F[:lim-1])
    obs=np.zeros((lim,3,3)); bg=np.zeros_like(obs)
    term=g.copy(); power=np.eye(3)
    for k in range(1,30):
        if k>1: term=fftconvolve(term,g)[:lim]
        power=power@A
        co=d if k==1 else (1-d)*p*(1-p)**(k-2)
        cb=(1-p)**k
        obs+=co*term[:,None,None]*power
        bg+=cb*term[:,None,None]*power
        if np.max(abs(power))*np.max(abs(term))<1e-12: break
    return obs,bg

def fit_conditional(conf,m,y,sigma):
    p=conf['pi_symptom'];q=conf['pi_trace'];n=len(m)
    fractions=m.sum(axis=0)/m.sum()
    smooth=gaussian_filter1d(m.sum(axis=1),sigma=sigma,mode='reflect')[:,None]*fractions
    smooth=np.maximum(smooth,.01)
    observed=m+y
    def loss(x):
        A=x.reshape(3,3); obs,bg=conditional_kernel(A,p,q)
        pred=np.zeros_like(y)
        for i in range(3):
            for j in range(3):
                pred[:,i]+=fftconvolve(observed[:,j],obs[:,i,j])[:n]+fftconvolve(smooth[:,j],bg[:,i,j])[:n]
        pred=np.maximum(pred,1e-8)
        return np.sum(pred-y*np.log(pred))
    sol=minimize(loss,np.ones(9)*.15,bounds=[(.0001,.85)]*9,method='L-BFGS-B',options={'maxiter':130})
    A=sol.x.reshape(3,3)
    return max(abs(np.linalg.eigvals(A))),A,sol.fun,sol.success

def fit(conf,m,y,sigma):
    p=conf['pi_symptom'];q=conf['pi_trace']; d=p+(1-p)*q
    # intensity of detected imported cases: common L(t), group-specific mu
    fractions=m.sum(axis=0)/m.sum()
    smooth=gaussian_filter1d(m.sum(axis=1),sigma=sigma,mode='reflect')[:,None]*fractions
    # for the known imports: d*K*m; hidden imports expected (1-p)*K*smooth
    n=len(m); residual=m-smooth
    smooth=np.maximum(smooth,0.01)
    def calc(x, ret=False):
        A=x.reshape(3,3)
        zd,zh=kernel(A,p,q,lim=110)
        # compute (1-p+d) z*smooth + d*z*residual
        pred=np.zeros_like(y)
        for i in range(3):
            for j in range(3):
                pred[:,i]+=fftconvolve(m[:,j],zd[:,i,j])[:n]+fftconvolve(smooth[:,j],zh[:,i,j])[:n]
        pred=np.maximum(pred,1e-9)
        if ret: return pred
        return np.sum(pred-y*np.log(pred))
    initial=np.ones((3,3))*.15
    start=minimize(calc,initial.ravel(),bounds=[(.0001,.85)]*9,method='L-BFGS-B',options={'maxiter':130,'ftol':2e-10})
    A=start.x.reshape(3,3)
    return max(abs(np.linalg.eigvals(A))),A,start.fun,start.success


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-dir',required=True);ap.add_argument('--output',required=True);args=ap.parse_args()
    c,m,y=get_data(args.data_dir)
    r1,_,_,_=fit(c,m,y,13)
    r2,_,_,_=fit_conditional(c,m,y,13)
    r=0.3*r1+0.7*r2
    with open(args.output,'w') as f: json.dump({'reproduction_number':float(r)},f)
if __name__=='__main__': main()
