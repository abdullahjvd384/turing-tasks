import numpy as np, sys, os, time
sys.path.insert(0, '../estimator')
import estimate
from sim import simulate
g,p,sk,sd=sys.argv[1:5]
lev,comps=eval(sys.argv[5])
y,s,m=simulate(int(sd),g,p,sk, npub=int(np.random.default_rng(int(sd)).integers(10000,12001)))
for nb,Kc in [(22,100),(40,140),(70,200)]:
    t0=time.time()
    M=estimate.Model(y,s,nb=nb,Kc=Kc)
    r=M.fit(np.array(lev),comps)
    print(nb,Kc,'true %.3f'%m,'ll %.2f mean %.4f'%(r['ll'],r['mean']),np.round(r['levels'],3),[(c['kind'],round(c['c'],3),round(c['w'],3)) for c in r['comps']],'t %.0f'%(time.time()-t0),flush=True)
