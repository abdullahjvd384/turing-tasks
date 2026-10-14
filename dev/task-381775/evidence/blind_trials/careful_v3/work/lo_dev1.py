import numpy as np, pandas as pd, sys
import selmod
d=pd.read_csv('../data/literature_1/studies.csv')
pr=selmod.Problem(d.estimate.values,d.std_error.values)
for lev in [(0.1,0.5,1),(0.3,0.6,1),(0.15,0.3,1),(0.5,0.8,1)]:
    r=pr.fit(np.array(lev),np.array([0.0,1.3]),np.array([0.03,0.03]))
    print(lev,'ll',round(r['ll'],2),'mean',round(r['mean'],4),np.round(r['levels'],3),np.round(r['c'],3),np.round(r['wd'],3),flush=True)
