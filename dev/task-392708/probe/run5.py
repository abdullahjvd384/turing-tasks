import os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
from run2 import SPECS
from run3 import kde_slope

def wvar(v, wts=None):
    return float(np.var(v))

def job(k):
    import gen, ref, est
    spec = SPECS[k % 4]
    s = gen.simulate(spec, 200 + k, sweeps=150)
    # truth: variance of log H over surveyed, non-rock raster
    Hr = s["Hr"]; nx, ny = Hr.shape
    gx = s["X0"] + (np.arange(nx) + .5) * gen.RES; gy = s["Y0"] + (np.arange(ny) + .5) * gen.RES
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    S = (GX >= 0) & (GX < spec["W"]) & (GY >= 0) & (GY < spec["H"]) & (Hr > 0)
    for x0, y0, x1, y1 in s["uns"]:
        S &= ~((GX >= x0) & (GX < x1) & (GY >= y0) & (GY < y1))
    Vt = float(np.var(np.log(Hr[S])))
    t = time.time()
    r = ref.estimate(s["x"], s["y"], spec["W"], spec["H"], s["rocks"], s["uns"], R0=5.0, rgrid=np.arange(3.0, 8.01, 0.25))
    r["t"] = time.time() - t
    P = est.prep(s["x"], s["y"], spec["W"], spec["H"], s["rocks"], s["uns"])
    est.RGRID = np.arange(3.0, 8.01, 0.25)
    c = {}
    for bw in (6, 10):
        ou, od = est.kde_offset(P, bw); v = est.fit_blocks(P, None, ou, od); v["V"] = wvar(ou); c[f"kde{bw}"] = v
    for bw in (10, 15):
        v = kde_slope(est, P, bw); ou, _ = est.kde_offset(P, bw); v["V"] = wvar(v["b"] * ou); c[f"kdeslope{bw}"] = v
    return k, spec, s["q"], Vt, r, c

if __name__ == "__main__":
    with Pool(4) as pool:
        for k, spec, q, Vt, r, c in pool.imap_unordered(job, range(8)):
            print(f"k={k} th={spec['theta']} q={q:.3f} Vtrue={Vt:.3f} (lsd^2={spec['lsd']**2:.2f}) | REF d=({r['theta']-spec['theta']:+.3f},{r['q']-q:+.3f}) V={r['V']:.3f} Vplug={r['V_plugin']:.3f} t={r['t']:.0f}")
            for m, v in c.items():
                print(f"      {m:11s} d=({v['theta']-spec['theta']:+.3f},{v['q']-q:+.3f}) V={v['V']:.3f}")
            sys.stdout.flush()
