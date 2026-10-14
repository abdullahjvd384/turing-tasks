import numpy as np, sys
from sim import simulate
import selmod
g, p, sk, sd = sys.argv[1:5]
y, s, m = simulate(int(sd), g, p, sk)
print('true', m)
pr = selmod.Problem(y, s)
lo, hi = pr.tq
width = 0.05
edges = np.arange(np.floor(lo / width) * width, np.ceil(hi / width) * width + width / 2, width)
O = np.bincount(np.searchsorted(edges, pr.t, side="right"), minlength=len(edges) + 1).astype(float)
r = pr.fit([1.0], [], [])
print('nc0', r['ll'], r['mean'])
print('props', selmod.proposals(pr, r, edges, O, ntop=5))
cuts = [float(x) for x in sys.argv[5].split(',')]
for x in cuts:
    for w0, ra in [(0.03, 0.3), (0.03, 3.0)]:
        lev, cs, ws = selmod.insert_component(r, x, w0, ra)
        r1 = pr.fit(lev, cs, ws, aG=r['aG'])
        print(' add', x, w0, ra, 'll', round(r1['ll'], 2), 'mean', round(r1['mean'], 4), np.round(r1['levels'], 3), np.round(r1['c'], 3), np.round(r1['wd'], 3))
        print('   props', [tuple(np.round(q, 2)) for q in selmod.proposals(pr, r1, edges, O, ntop=5)])
