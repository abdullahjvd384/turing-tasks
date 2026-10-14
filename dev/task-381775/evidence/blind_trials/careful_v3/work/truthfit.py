import numpy as np, sys
from sim import simulate
import selmod4
g,p,sk,sd=sys.argv[1:5]
lev=np.array(eval(sys.argv[5])); comps=eval(sys.argv[6])
y,s,m=simulate(int(sd),g,p,sk)
M=selmod4.Model(y,s)
r=M.fit(lev,comps)
print(g,p,sk,sd,'true',m,'fit ll',round(r['ll'],2),'mean',round(r['mean'],4),np.round(r['levels'],3),[(c['kind'],round(c['c'],3),round(c['w'],3)) for c in r['comps']])
