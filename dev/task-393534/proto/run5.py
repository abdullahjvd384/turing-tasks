import sys, time
import numpy as np
from gen import simulate
from fit import build, fit_lbfgs, fit_smooth, fit_blocks, fit_const, lost
from run1 import report, blogis
from run3 import cfg

def roster(rng):
    # 10 h day in 5 two-hour blocks, counters 2..6 (a few patterns)
    cs = rng.choice([2, 3, 4, 5, 6], size=5)
    return [(120.0 * i, int(cs[i])) for i in range(5)]

form, seed, pm, K = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
c = cfg(form, pm, 0.7)
c["roster"] = roster
rec, B, A = simulate(seed, c); J = len(rec)
print(f"{form} roster seed {seed}: tickets {J} (no-shows {int((rec[:,5]==0).sum())}), balked {B} ({B/A:.3f})", flush=True)
for tc in (True, False):
    Tm, Mm, starts, nst = build(rec, c["T_open"], c["c"], c["days"], true_count=tc, rosters=c["_rosters"])
    t0 = time.time()
    f = fit_lbfgs(Tm, Mm, starts, nst, K=K)
    print(f"  lbfgs {time.time()-t0:.0f}s it {f['it']} lam {np.round(np.sort(f['lam']),3)}")
    report(f"K{K} {'TRUE' if tc else 'disp'}", f["beta"], f["lam_bar"], Tm, B, J, c["b"])
    if not tc:
        for h in (2.0, 4.0, 8.0):
            g = fit_smooth(Tm, Mm, starts, nst, h)
            report(f"smooth{h}", g["beta"], g["lam_bar"], Tm, B, J, c["b"])
        g = fit_const(Tm, Mm); report("const", g["beta"], g["lam_bar"], Tm, B, J, c["b"])
