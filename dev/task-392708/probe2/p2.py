import os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
from p1 import SPECS
def job(i):
    import mg, ctl
    s = SPECS[i % 4]; d = mg.simulate(s, 600 + i); t = d["t"]; T = d["T"]
    r = dict(n=len(t))
    r["scan_tau"] = ctl.scan_max(t, s["tau"])
    r["scan_curve"] = ctl.scan_curve(t, [60, 120, 180, 240, 300, 400, 600])
    for b in (None, 1800., 3600., 7200.):
        r[f"dip{b}"] = ctl.dip_K(t, T, s["tau"], b)[0]
    r["peak"] = ctl.peak_K(t, T, s["tau"])
    return i, s, r
if __name__ == "__main__":
    with Pool(4) as pool:
        for i, s, r in pool.imap(job, range(8)):
            print(f"K={s['K']} tau={s['tau']:.0f} n={r['n']} scan(tau)={r['scan_tau']} curve={r['scan_curve']} dip none={r['dipNone']:.1f} 30m={r['dip1800.0']:.1f} 1h={r['dip3600.0']:.1f} 2h={r['dip7200.0']:.1f} peakK={r['peak'][0]:.1f} (P={r['peak'][1]:.0f})")
