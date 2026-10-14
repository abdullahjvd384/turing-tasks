import numpy as np, time, sys
from sim import simulate
import est3
g,p,sk=sys.argv[1:4]; seeds=range(int(sys.argv[4]),int(sys.argv[5]))
init=eval(sys.argv[6])
for sd in seeds:
    y,s,m=simulate(sd,g,p,sk)
    t0=time.time(); pr=est3.Problem(y,s); r=pr.fit(init)
    print(g,p,sk,sd,'true',round(m,4),'est',round(r['mean'],4),'err',round(r['mean']-m,4),[tuple(np.round(c,3)) for c in r['comps']],'ll',round(r['ll'],2),r['nit'],'t',round(time.time()-t0,1),flush=True)
