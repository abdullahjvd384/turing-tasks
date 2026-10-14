import numpy as np, sys, time
import selmod4
from sim import simulate
g,p,sk=sys.argv[1:4]; seeds=[int(x) for x in sys.argv[4].split(',')]
for sd in seeds:
    y,s,m=simulate(sd,g,p,sk, npub=int(np.random.default_rng(sd).integers(10000,12001)))
    out=[]
    for nb,Kc in [(40,140),(60,180)]:
        t0=time.time()
        M=selmod4.Model(y,s,nb=nb,Kc=Kc)
        r=M.fit(np.array([0.1,1]),[dict(kind='logi',c=1.5,w=0.5)])
        out.append('nb%d ll %.2f mean %.4f err %+.4f lo %.3f t %.0f'%(nb,r['ll'],r['mean'],r['mean']-m,r['levels'][0],time.time()-t0))
    print(g,p,sk,sd,' | '.join(out),flush=True)
