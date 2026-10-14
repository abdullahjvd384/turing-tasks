import numpy as np, json
import sys
sys.path.insert(0,'../estimator'); import estimate
def simulate_boot(i, seed, npub=None):
    M=json.load(open(f'logs/bootmodel_{i}.json'))
    rng=np.random.default_rng(seed)
    th=np.array(M['theta']); w=np.array(M['w']); s_obs=np.array(M['s']); c=np.array(M['c'])
    dth=np.diff(th).min()
    ps=(1/c)/np.sum(1/c)
    r=dict(levels=np.array(M['levels']),comps=M['comps'])
    if npub is None: npub=len(s_obs)
    ys=[]; ss=[]; tot=0
    while tot<npub:
        n=50000
        s=np.clip(rng.choice(s_obs,n,p=ps)*np.exp(rng.normal(0,0.02,n)),0.1,0.5)
        t_=rng.choice(len(th),n,p=w/w.sum()); theta=th[t_]+rng.uniform(-dth/2,dth/2,n)
        y=theta+s*rng.standard_normal(n)
        keep=rng.random(n)<estimate.pvals(r,y/s)
        ys.append(y[keep]); ss.append(s[keep]); tot+=keep.sum()
    return np.concatenate(ys)[:npub], np.concatenate(ss)[:npub], float(w@th/w.sum())
