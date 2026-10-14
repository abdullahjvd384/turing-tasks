import numpy as np, sys
from sim import simulate
import selmod4
g,p,sk,sd=sys.argv[1:5]
lev1=np.array(eval(sys.argv[5])); comps1=eval(sys.argv[6]); lev2=np.array(eval(sys.argv[7])); comps2=eval(sys.argv[8])
y,s,m=simulate(int(sd),g,p,sk)
for ridge in [1e-4,1e-6,0.0]:
    for nb in [22,34]:
        M=selmod4.Model(y,s,ridge=ridge,nb=nb)
        r1=M.fit(lev1,comps1); r2=M.fit(lev2,comps2)
        print(g,p,'ridge',ridge,'nb',nb,'m1 ll %.2f mean %.4f'%(r1['ll'],r1['mean']),'m2 ll %.2f mean %.4f'%(r2['ll'],r2['mean']),'LR %.1f'%(2*(r2['ll']-r1['ll'])),flush=True)
