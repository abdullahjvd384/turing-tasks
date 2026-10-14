import numpy as np, time, sys
from sim import simulate
import est2
g,p,sk=sys.argv[1:4]; seeds=range(int(sys.argv[4]),int(sys.argv[5]))
for sd in seeds:
    y,s,m=simulate(sd,g,p,sk)
    t0=time.time(); r=est2.estimate(y,s,verbose=True)
    print(g,p,sk,sd,'true',round(m,4),'est',round(r['mean'],4),'err',round(r['mean']-m,4),'edges',np.round(r['edges_used'],2),'p',np.round(np.exp(r['beta']-r['beta'].max()),3),'t',round(time.time()-t0,1),flush=True)
