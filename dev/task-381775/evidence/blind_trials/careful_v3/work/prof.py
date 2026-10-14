import numpy as np, pandas as pd, time, cProfile, pstats, sys
sys.path.insert(0,'../estimator'); import estimate
d=pd.read_csv('../data/literature_1/studies.csv')
for nb,Kc in [(22,100),(40,140)]:
    M=estimate.Model(d.estimate.values,d.std_error.values,nb=nb,Kc=Kc)
    comps=[dict(kind='step',c=0.0,w=0),dict(kind='step',c=1.3,w=0)]
    t0=time.time(); M.nfev=0
    r=M.fit(np.array([0.1,0.45,1]),comps)
    print(nb,Kc,'fit time',time.time()-t0,'nfev',M.nfev,'nit',r['nit'],'ll',r['ll'],'mean',r['mean'])
    t0=time.time()
    for i in range(50): M.fobj(r['x'],r['comps'])
    print('  per fobj ms',(time.time()-t0)/50*1000)
cProfile.run("M.fobj(r['x'],r['comps'])",'logs/prof.out')
p=pstats.Stats('logs/prof.out'); p.sort_stats('tottime').print_stats(8)
