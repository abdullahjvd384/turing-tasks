import json, numpy as np
R=[json.loads(l) for l in open('logs/bounddb.jsonl')]
for usepavg in [False, True]:
  for F in [0, 1, 3, 10, 30]:
    errs={'2':[], '2b':[]}
    for r in R:
        lls=[]; means=[]
        for k in ['ramp','logi']:
            d=r[k]
            lls.append(d['ll']); means.append(d['pavg'] if usepavg else d['mean'])
            lls.append(d['bll']+np.log(F) if F>0 else -np.inf); means.append(d['bmean'])
        lls=np.array(lls); w=np.exp(lls-lls.max()); w/=w.sum()
        errs[r['lit']].append(w@np.array(means)-r['true'])
    s=' | '.join(f"{k}: mean {np.mean(v):+.4f} rms {np.sqrt(np.mean(np.square(v))):.4f} max {np.max(np.abs(v)):.4f}" for k,v in errs.items())
    print('pavg' if usepavg else 'mle ', 'F', F, s)
