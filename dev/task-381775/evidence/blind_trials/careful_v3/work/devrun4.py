import numpy as np, pandas as pd, sys
import select4 as select3
i=int(sys.argv[1])
d=pd.read_csv(f'../data/literature_{i}/studies.csv')
path,m=select3.run(d.estimate.values,d.std_error.values,maxc=3,verbose=True)
