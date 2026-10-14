import numpy as np, sys, os
sys.path.insert(0, '../estimator')
import estimate
from sim import simulate
g,p,sk,sd=sys.argv[1:5]
y,s,m=simulate(int(sd),g,p,sk, npub=int(np.random.default_rng(int(sd)).integers(10000,12001)))
M=estimate.Model(y,s)
for spec in sys.argv[5:]:
    lev,comps=eval(spec)
    r=M.fit(np.array(lev),comps)
    print(g,p,sk,sd,'true %.3f'%m,'ll %.2f mean %.4f'%(r['ll'],r['mean']),np.round(r['levels'],3),[(c['kind'],round(c['c'],3),round(c['w'],3)) for c in r['comps']],flush=True)
