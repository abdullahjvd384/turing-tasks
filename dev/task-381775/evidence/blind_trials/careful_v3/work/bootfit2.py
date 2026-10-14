import numpy as np, pandas as pd, sys, json
sys.path.insert(0,'../estimator'); import estimate
from boundlib import fit_bound
d=pd.read_csv('../data/literature_2/studies.csv'); y,s=d.estimate.values,d.std_error.values
m=estimate.Model(y,s)
r=m.fit(np.array([0.15,1.0]),[dict(kind='logi',c=2.0,w=0.45)]); rb=fit_bound(m,r)
x=m.pack(rb['g'],rb['levels'],rb['comps']); g,w,b,cs,ws=m.unpack(x,rb['comps'])
lv,pt,Qm,_=m.p_parts(b,cs,ws,rb['comps']); ci=m.interp(Qm@w)
json.dump(dict(theta=list(m.theta),w=list(rb['w']),levels=list(rb['levels']),comps=rb['comps'],s=list(s),c=list(ci),mean=rb['mean']),open('logs/bootmodel_2b.json','w'))
print('2b',rb['mean'],rb['levels'],rb['comps'],rb['ll'])
