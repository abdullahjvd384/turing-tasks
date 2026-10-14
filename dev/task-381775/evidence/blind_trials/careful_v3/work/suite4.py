import numpy as np, time, sys, json, os
from sim import simulate
import select4 as select3
scen=[l.split() for l in open(sys.argv[1]).read().strip().splitlines()]
out=open(sys.argv[2],'a')
maxc=int(sys.argv[3]) if len(sys.argv)>3 else 4
for g,p,sk,sd in scen:
    if os.path.exists('STOP'): break
    y,s,m=simulate(int(sd),g,p,sk)
    t0=time.time(); path,mm=select3.run(y,s,maxc=maxc)
    rec=dict(g=g,p=p,s=sk,seed=int(sd),true=m,time=time.time()-t0,
             path=[dict(nc=q['nc'],ll=q['ll'],mean=q['mean'],lr=q['lr'],lev=list(q['r']['levels']),comps=q['r']['comps']) for q in path])
    out.write(json.dumps(rec)+'\n'); out.flush()
    print(g,p,sk,sd,'true',round(m,3),' '.join(f"{q['nc']}:{q['mean']:.3f}({q['lr'] or 0:.0f})" for q in path),'t',round(time.time()-t0),flush=True)
