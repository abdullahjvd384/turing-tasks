import numpy as np, sys
import selmod4
from sim import simulate
g,p,sk=sys.argv[1:4]; seeds=[int(x) for x in sys.argv[4].split(',')]
for sd in seeds:
    y,s,m=simulate(sd,g,p,sk, npub=int(np.random.default_rng(sd).integers(10000,12001)))
    M=selmod4.Model(y,s); out=[]
    for kind,w0 in [('ramp',0.85),('logi',0.5)]:
        r=M.fit(np.array([0.1,1]),[dict(kind=kind,c=1.5,w=w0)])
        out.append('%s ll %.2f mean %.4f err %+.4f lo %.3f'%(kind,r['ll'],r['mean'],r['mean']-m,r['levels'][0]))
    print(g,p,sk,sd,' | '.join(out),flush=True)
