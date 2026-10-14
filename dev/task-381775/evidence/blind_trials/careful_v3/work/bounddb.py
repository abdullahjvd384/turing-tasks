import numpy as np, sys, json, time
sys.path.insert(0,'../estimator'); import estimate
from bootsim import simulate_boot
from boundlib import fit_bound
jobs=[l.split() for l in open(sys.argv[1]).read().strip().splitlines()]
out=open(sys.argv[2],'a')
for lit,seed in jobs:
    y,s,truth=simulate_boot(lit,int(seed))
    m=estimate.Model(y,s)
    rec=dict(lit=lit,seed=int(seed),true=truth)
    for kind,w0 in [('ramp',0.77),('logi',0.45)]:
        r=m.fit(np.array([0.15,1.0]),[dict(kind=kind,c=2.0,w=w0)])
        rb=fit_bound(m,r)
        pa=estimate.profile_mean(m,r,0,time.time()+1e9)
        pb=estimate.profile_mean(m,rb,0,time.time()+1e9)
        rec[kind]=dict(ll=r['ll'],mean=r['mean'],pavg=pa,lo=float(r['levels'].min()),bll=rb['ll'],bmean=rb['mean'],bpavg=pb)
    out.write(json.dumps(rec)+'\n'); out.flush()
    print(lit,seed,'true %.4f'%truth,{k:{kk:round(vv,4) for kk,vv in v.items()} for k,v in rec.items() if isinstance(v,dict)},flush=True)
