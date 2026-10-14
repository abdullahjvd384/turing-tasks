import numpy as np, time, sys, json
from sim import simulate
import selmod
scen=[l.split() for l in open(sys.argv[1]).read().strip().splitlines()]
out=open(sys.argv[2],'a')
for g,p,sk,sd in scen:
    y,s,m=simulate(int(sd),g,p,sk)
    t0=time.time(); path,pr=selmod.run(y,s,maxc=4)
    rec=dict(g=g,p=p,s=sk,seed=int(sd),true=m,time=time.time()-t0,
             path=[dict(nc=q['nc'],ll=q['ll'],mean=q['mean'],lr=q.get('lr',None),lev=list(q['r']['levels']),c=list(q['r']['c']),wd=list(q['r']['wd'])) for q in path])
    out.write(json.dumps(rec)+'\n'); out.flush()
    print(g,p,sk,sd,'true',round(m,3),' '.join(f"{q['nc']}:{q['mean']:.3f}({q.get('lr',0) or 0:.0f})" for q in path),'t',round(time.time()-t0),flush=True)
