"""Gradient check and a trial of the grid-G positive variant on development seeds.
Usage: python dev_gridg.py [TYPE] [K] [s_lo]
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gridg_variant as GV  # noqa: E402
import sp_core as sp  # noqa: E402

tid = int(sys.argv[1]) if len(sys.argv) > 1 else 13
K = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
s_lo = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
t = sp.TYPES2[tid]
y, s, truth, share = sp.generate(t["G"], t["p"], 990700 + tid, K, s_lo, 0.5)
g = GV.GridG(y, s)
rng = np.random.default_rng(0)
for R, lam in ((0, []), (2, [-0.8, 0.4]), (2, [-3.5, 1.5])):
    x = np.concatenate([rng.normal(0, 0.3, g.J), lam, np.linspace(0.0, 2.0, R),
                        np.log(rng.uniform(0.2, 1.0, R))])
    v, gr = g.obj(x, R)
    gn = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x); e[i] = 1e-6
        gn[i] = (g.obj(x + e, R)[0] - g.obj(x - e, R)[0]) / 2e-6
    print("R=%d value %.2f max |grad - fd| / max |grad| = %.2e"
          % (R, v, np.abs(gr - gn).max() / np.abs(gr).max()), flush=True)
t0 = time.time()
est, R = g.run()
print("T%d K=%d s_lo=%g grid_g err %+.4f R=%d %.0fs" % (tid, K, s_lo, est - truth, R, time.time() - t0))
