import numpy as np, pandas as pd, sys
import selmod4
i=int(sys.argv[1]); lev,comps=eval(sys.argv[2])
d=pd.read_csv(f'../data/literature_{i}/studies.csv')
for nb,Kc in [(22,100),(60,180)]:
    M=selmod4.Model(d.estimate.values,d.std_error.values,nb=nb,Kc=Kc)
    r=M.fit(np.array(lev),comps)
    w=r['w']; th=M.theta
    cdf=np.cumsum(w)
    qs=[th[np.searchsorted(cdf,q)] for q in [0.01,0.05,0.1,0.25,0.5,0.75,0.9,0.95,0.99]]
    sd=np.sqrt(w@(th-r['mean'])**2)
    print(i,nb,'ll %.2f mean %.4f sd %.3f'%(r['ll'],r['mean'],sd),'q',np.round(qs,3),'mass|th|<0.05: %.3f'%w[np.abs(th)<0.05].sum(),flush=True)
    # coarse histogram of G
    edges=np.arange(-1.0,1.61,0.1); h=np.array([w[(th>=a)&(th<a+0.1)].sum() for a in edges])
    print('   G hist', ' '.join(f'{a:.1f}:{b:.3f}' for a,b in zip(edges,h) if b>0.002))
