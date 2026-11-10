import json, sys
for f in sys.argv[1:]:
    for l in open(f):
        r=json.loads(l); print(f[:4], r['mode'],r['data'],r['secs'],'A%.3f rho%+.3f f%.3f'%(r['maxA'],r['rho'],r['maxf']),'relV',[round(v,2) for v in r['relV']],'corr %.3f t %.3f'%(r['corr'],r['corr_t']))
