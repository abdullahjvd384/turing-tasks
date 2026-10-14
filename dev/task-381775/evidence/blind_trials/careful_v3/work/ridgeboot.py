import numpy as np, sys
sys.path.insert(0,'../estimator'); import estimate
from bootsim import simulate_boot
seeds=[int(x) for x in sys.argv[1].split(',')]
for sd in seeds:
    y,s,truth=simulate_boot('2',sd)
    out=[]
    for ridge,nb in [(1e-6,32),(1e-5,32),(1e-4,32),(1e-6,16)]:
        m=estimate.Model(y,s,ridge=ridge,nb=nb)
        r=m.fit(np.array([0.15,1.0]),[dict(kind='ramp',c=2.0,w=0.77)])
        out.append('r%.0e/nb%d %+.4f'%(ridge,nb,r['mean']-truth))
    print(sd,' '.join(out),flush=True)
