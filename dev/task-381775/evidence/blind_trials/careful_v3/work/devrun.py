import numpy as np, pandas as pd, sys, json
import selmod
i=int(sys.argv[1])
d=pd.read_csv(f'../data/literature_{i}/studies.csv')
path,pr=selmod.run(d.estimate.values,d.std_error.values,maxc=4,verbose=True)
