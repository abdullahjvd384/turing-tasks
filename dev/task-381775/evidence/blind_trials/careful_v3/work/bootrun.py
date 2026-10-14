import numpy as np, sys, json, time, os
sys.path.insert(0,'../estimator'); import estimate
from bootsim import simulate_boot
jobs=[l.split() for l in open(sys.argv[1]).read().strip().splitlines()]
out=open(sys.argv[2],'a')
for lit,seed in jobs:
    if os.path.exists('STOP'): break
    y,s,truth=simulate_boot(lit,int(seed))
    t0=time.time(); r,path=estimate.select(y,s)
    rec=dict(lit=lit,seed=int(seed),true=truth,mean=r['mean'],final=r['final_mean'],time=time.time()-t0,
             path=[dict(nc=q['nc'],mean=q['mean'],lr=q['lr'],comps=q['comps']) for q in path])
    out.write(json.dumps(rec)+'\n'); out.flush()
    print(f"boot lit{lit} seed {seed} true {truth:.4f} best {r['mean']:.4f} final {r['final_mean']:.4f} err {r['final_mean']-truth:+.4f} t {time.time()-t0:.0f} | "+' '.join(f"{q['nc']}:{q['mean']:.3f}({q['lr'] or 0:.0f})" for q in path),flush=True)
