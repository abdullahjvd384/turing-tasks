import numpy as np, time, sys
from sim import simulate
import est1
g,p,sk=sys.argv[1:4]; seeds=range(int(sys.argv[4]),int(sys.argv[5])); edges=np.array([float(x) for x in sys.argv[6].split(',')])
for sd in seeds:
    y,s,m=simulate(sd,g,p,sk)
    t0=time.time(); r=est1.fit(y,s,return_all=True,K=120,M=200,maxiter=4000,edges=edges)
    print(g,p,sk,sd,'true',round(m,4),'est',round(r['mean'],4),'err',round(r['mean']-m,4),'it',r['res'].nit,'t',round(time.time()-t0,1),np.round(np.exp(r['b']-r['b'].max()),3),flush=True)
