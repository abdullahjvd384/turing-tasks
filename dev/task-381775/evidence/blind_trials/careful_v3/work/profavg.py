import numpy as np, sys, json
from scipy.optimize import minimize
sys.path.insert(0,'../estimator'); import estimate
from bootsim import simulate_boot
lit=sys.argv[1]; seeds=[int(x) for x in sys.argv[2].split(',')]
def fix_c_fit(m, r, c):
    comps=[dict(cp) for cp in r['comps']]; comps[0]['c']=c
    x=m.pack(r['g'],r['levels'],comps)
    bd=m.bounds(comps); j=m.nG+len(comps)+1
    bd[j]=(c,c)
    lo=np.array([l if l is not None else -np.inf for l,h in bd]); hi=np.array([h if h is not None else np.inf for l,h in bd])
    res=minimize(lambda z: m.fobj(z,comps),np.clip(x,lo,hi),jac=True,method='L-BFGS-B',bounds=bd,options=dict(maxiter=3000,ftol=1e-10,gtol=1e-7))
    return m.result(res.x,comps)
for sd in seeds:
    y,s,truth=simulate_boot(lit,sd)
    m=estimate.Model(y,s)
    out=[]
    for kind,w0 in [('ramp',0.77),('logi',0.45)]:
        r=m.fit(np.array([0.15,1.0]),[dict(kind=kind,c=2.0,w=w0)])
        c0=r['comps'][0]['c']
        lls=[];means=[]
        for c in np.arange(c0-0.4,c0+0.401,0.05):
            q=fix_c_fit(m,r,c); lls.append(q['ll']); means.append(q['mean'])
        lls=np.array(lls); wts=np.exp(lls-lls.max()); avg=wts@np.array(means)/wts.sum()
        out.append((kind,r['ll'],r['mean'],avg))
    llr,llg=out[0][1],out[1][1]
    wr=1/(1+np.exp(llg-llr))
    print(f"seed {sd} true {truth:.4f} | ramp mle {out[0][2]:.4f} avg {out[0][3]:.4f} ll {llr:.2f} | logi mle {out[1][2]:.4f} avg {out[1][3]:.4f} ll {llg:.2f} | mix-mle {wr*out[0][2]+(1-wr)*out[1][2]:.4f} mix-avg {wr*out[0][3]+(1-wr)*out[1][3]:.4f}",flush=True)
