import numpy as np, time, sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'estimator'))
import estimate
from sim import simulate
scen=[l.split() for l in open(sys.argv[1]).read().strip().splitlines()]
out=open(sys.argv[2],'a')
for g,p,sk,sd in scen:
    if os.path.exists('STOP'): break
    y,s,m=simulate(int(sd),g,p,sk, npub=int(np.random.default_rng(int(sd)).integers(10000,12001)))
    t0=time.time()
    r,path=estimate.select(y,s)
    rec=dict(g=g,p=p,s=sk,seed=int(sd),true=m,est=r['final_mean'],best=r['mean'],err=r['final_mean']-m,time=time.time()-t0,
             path=[dict(nc=q['nc'],mean=q['mean'],lr=q['lr'],comps=q['comps']) for q in path])
    out.write(json.dumps(rec)+'\n'); out.flush()
    print(f"{g} {p} {sk} {sd} true {m:.3f} best {r['mean']:.3f} est {r['final_mean']:.3f} err {r['final_mean']-m:+.3f} nc {len(path)-1} t {time.time()-t0:.0f} | "+' '.join(f"{q['nc']}:{q['mean']:.3f}({q['lr'] or 0:.0f})" for q in path),flush=True)
