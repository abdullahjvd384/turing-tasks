import numpy as np, sys
from sim import simulate
import selmod
g, p, sk, sd = sys.argv[1:5]
lev = np.array(eval(sys.argv[5])); cs = np.array(eval(sys.argv[6])); ws = np.array(eval(sys.argv[7]))
y, s, m = simulate(int(sd), g, p, sk)
pr = selmod.Problem(y, s)
r = pr.fit(lev, cs, ws)
print(g, p, sk, sd, 'true', m, 'truth-init fit ll', round(r['ll'], 2), 'mean', round(r['mean'], 4), np.round(r['levels'], 3), np.round(r['c'], 3), np.round(r['wd'], 3), flush=True)
r0 = pr.fit([1.0], [], [])
r2 = pr.fit(lev, cs, ws, aG=r0['aG'])
print('  warmG from nc0: ll', round(r2['ll'], 2), 'mean', round(r2['mean'], 4), np.round(r2['levels'], 3))
