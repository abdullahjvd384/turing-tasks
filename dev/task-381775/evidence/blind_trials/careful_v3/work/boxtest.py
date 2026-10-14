import numpy as np, sys, time
sys.path.insert(0,'../estimator'); import estimate
from sim import simulate
g,p,sk=sys.argv[1:4]; seeds=[int(x) for x in sys.argv[4].split(',')]
lev,comps=eval(sys.argv[5])
for sd in seeds:
    y,s,m=simulate(sd,g,p,sk, npub=int(np.random.default_rng(sd).integers(10000,12001)))
    out=[]
    for nb,Kc in [(32,120),(60,180),(100,250)]:
        t0=time.time(); M=estimate.Model(y,s,nb=nb,Kc=Kc); r=M.fit(np.array(lev),comps)
        out.append('nb%d ll %.2f err %+.4f t%.0f'%(nb,r['ll'],r['mean']-m,time.time()-t0))
    print(g,p,sk,sd,' | '.join(out),flush=True)
