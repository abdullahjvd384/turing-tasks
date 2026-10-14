# fit each dev literature once and store the fitted generative model (for parametric-bootstrap replicas)
import numpy as np, pandas as pd, sys, json
sys.path.insert(0,'../estimator'); import estimate
i=int(sys.argv[1])
d=pd.read_csv(f'../data/literature_{i}/studies.csv')
y,s=d.estimate.values,d.std_error.values
r,path=estimate.select(y,s)
m=estimate.Model(y,s)
# c(s) at each published study under the fitted model
x=m.pack(r['g'],r['levels'],r['comps'])
g,w,b,cs,ws=m.unpack(x,r['comps'])
lv,pt,Qm,_=m.p_parts(b,cs,ws,r['comps'])
ci=m.interp(Qm@w)
json.dump(dict(theta=list(m.theta),w=list(r['w']),levels=list(r['levels']),comps=r['comps'],s=list(s),c=list(ci),mean=r['mean'],final_mean=r['final_mean']),open(f'logs/bootmodel_{i}.json','w'))
print(i,'mean',r['mean'],'final',r['final_mean'],r['comps'],r['levels'])
