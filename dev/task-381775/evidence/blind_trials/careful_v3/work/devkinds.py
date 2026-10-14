import numpy as np, pandas as pd, sys
import selmod4
i=int(sys.argv[1])
d=pd.read_csv(f'../data/literature_{i}/studies.csv')
M=selmod4.Model(d.estimate.values,d.std_error.values)
for spec in sys.argv[2:]:
    lev,comps=eval(spec)
    r=M.fit(np.array(lev),comps)
    print(i,'ll %.2f mean %.4f'%(r['ll'],r['mean']),np.round(r['levels'],3),[(c['kind'],round(c['c'],3),round(c['w'],3)) for c in r['comps']],flush=True)
