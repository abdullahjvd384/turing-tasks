import numpy as np, time
from bounds_hp import bracket
cases=[("chk100",np.array([[1,100.],[100,1]]),10.0),("chk1e4",np.array([[1,1e4],[1e4,1]]),100.0),("sq25_100",np.array([[100.,1],[1,1]]),np.sqrt(301/103))]
for name,a,ex in cases:
    for p,L,q in ((4,8,0.2),(4,12,0.2),(4,16,0.2),(4,16,0.1),(4,20,0.1)):
        t=time.time(); U,Lo,N=bracket(a,p,L,q,3)
        print(f"{name} p={p} L={L} q={q} N={N}: relgap={(U[0,0]-Lo[0,0])/ex:+.2e} Uerr={(U[0,0]-ex)/ex:+.2e} Lerr={(Lo[0,0]-ex)/ex:+.2e} {time.time()-t:.1f}s",flush=True)
