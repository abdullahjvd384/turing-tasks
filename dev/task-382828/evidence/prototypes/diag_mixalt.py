import sys, json, math, numpy as np, pandas as pd
sys.path.insert(0,'dev/task-382828/provenance'); sys.path.insert(0,'dev/task-382828/evidence'); sys.path.insert(0,'dev/task-382828/evidence/prototypes')
import generate_data as GD, variants as V, proto_q as PQ
E=V.E
spec=sys.argv[1]; T='tasks/task-382828/tests/data'
S=GD.HIDDEN[spec]; tq=PQ.truth_q(S)
gal=pd.read_csv(f'{T}/{spec}/hidden_galaxies.csv'); meta=json.load(open(f'{T}/{spec}/hidden_survey.json'))
a0,b0=E.quick_start(gal,meta)
spec_alt=V.VARIANTS['mix_alt']
one=V.Variant(gal,meta,**{**spec_alt,'shape':'fixed'}); r1=one.fit(one.base_start(a0,b0))
v=V.Variant(gal,meta,**spec_alt); k=2+v.ns+v.nk
def q_of(x):
    a,b,c,th,delta,phi,kappa=v.split(x); out=[]
    for e in PQ.ETAS:
        sig=math.exp(np.interp(e,v.G,v.S@c)); f=1/(1+math.exp(-np.interp(e,v.G,v.F@phi)))
        out.append([PQ.mix_quantile(p,[1-f,f],[-f*delta,(1-f)*delta],[sig,sig*math.exp(kappa)]) for p in PQ.PS])
    return np.array(out)
starts=E.mixture_starts(v,a0,b0,r1.x)
# truth-like start: Delta, logistic fraction, kappa=0
p=E.mixture_starts(v,a0,b0,r1.x)[0].copy(); p[k]=S['Delta']
fe=lambda e: S['fe_lo']+(S['fe_hi']-S['fe_lo'])/(1+np.exp(-(e-S['fe_mid'])/S['fe_w']))
kn=np.array([2.2,2.5,2.8]); p[k+1:k+1+v.nf]=np.log(fe(kn)/(1-fe(kn))); p[-1]=0.0
starts.append(p)
for p0 in starts[2:]+[starts[0],starts[1]]:
    for kap in (0.0, 0.5, -0.5):
        q0=p0.copy(); q0[-1]=kap
        r=v.fit(q0); dq=q_of(r.x)-tq
        print('kappa0 %+.1f nll %.2f'%(kap,r.fun),'Delta %.3f kappa %+.3f'%(r.x[k],r.x[-1]),'q err',np.round(dq,3).tolist(),flush=True)
