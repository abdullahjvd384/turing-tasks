import numpy as np, pandas as pd, sys
import est1
i=int(sys.argv[1])
d=pd.read_csv(f'../data/literature_{i}/studies.csv')
r=est1.fit(d.estimate.values,d.std_error.values,return_all=True,K=120,M=200,maxiter=5000,verbose=True)
print('lit',i,'mean',r['mean'])
e=r['edges']; p=np.exp(r['b']-r['b'].max())
print(' '.join(f'{a:.1f}:{b:.2f}' for a,b in zip(np.concatenate([[-99],e]),p)))
w=r['w'];th=r['theta']
print('G support (w>0.005):',[(round(a,2),round(b,3)) for a,b in zip(th,w) if b>0.005])
