import numpy as np, sys, time
from sim import simulate
import select4
g,p,sk,sd=sys.argv[1:5]; maxc=int(sys.argv[5]) if len(sys.argv)>5 else 3
y,s,m=simulate(int(sd),g,p,sk)
print('true',m,flush=True)
t0=time.time(); path,mm=select4.run(y,s,maxc=maxc,verbose=True); print('time',time.time()-t0)
