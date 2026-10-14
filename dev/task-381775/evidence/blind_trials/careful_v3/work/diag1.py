import numpy as np, time, sys
from sim import simulate
import est2
for sd in [10,11,12]:
    y,s,m=simulate(sd,'spike0','lit1','bimodal')
    pr=est2.Problem(y,s,width=0.04)  # grid multiple of 0.04 -> 1.28 is on it, 0 too
    e=pr.edges; c0=int(np.argmin(abs(e-0))); c1=int(np.argmin(abs(e-1.28)))
    print('edges',e[c0],e[c1])
    r=pr.fit([c0,c1])
    print(sd,'true-cut fit mean',round(r['mean'],4),'ll',round(r['ll'],2))
    stat,j=pr.best_split(r); print(' best split',e[j],round(stat,1))
    for jj in [j, int(np.argmin(abs(e-0.2))), int(np.argmin(abs(e-0.68)))]:
        cuts=sorted([c0,c1,jj]); r2=pr.fit(cuts)
        print('  add',e[jj],'LR',round(2*(r2['ll']-r['ll']),1),'mean',round(r2['mean'],4))
