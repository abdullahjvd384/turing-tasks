import os, sys, time, json
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
B = dict(W=480, H=300, buf=15, rock_frac=0.06, uns_frac=0.08)
SPECS = [
    dict(B, beta=0.06, cell_area=1500, lsd=0.7, h=0.5, R=5.0, theta=-0.8),
    dict(B, beta=0.08, cell_area=2500, lsd=0.6, h=0.7, R=4.0, theta=-1.1),
    dict(B, beta=0.05, cell_area=1000, lsd=0.8, h=0.4, R=6.5, theta=-0.5),
    dict(B, beta=0.07, cell_area=2000, lsd=0.7, h=0.6, R=5.5, theta=-0.65),
]
def job(k):
    import gen, ref, est
    spec = SPECS[k % 4]
    s = gen.simulate(spec, 200 + k, sweeps=150)
    t = time.time()
    r = ref.estimate(s["x"], s["y"], spec["W"], spec["H"], s["rocks"], s["uns"], R0=5.0, rgrid=np.arange(3.0, 8.01, 0.25))
    r["t"] = time.time() - t
    P = est.prep(s["x"], s["y"], spec["W"], spec["H"], s["rocks"], s["uns"])
    est.RGRID = np.arange(3.0, 8.01, 0.25)
    c = dict(homog=est.fit_blocks(P, None), block40=est.fit_blocks(P, 40))
    def Hat(px, py):
        ix = ((px - s["X0"]) / gen.RES).astype(int); iy = ((py - s["Y0"]) / gen.RES).astype(int)
        return np.log(np.maximum(s["Hr"][ix, iy], 1e-12))
    c["oracleH"] = est.fit_blocks(P, None, Hat(P["ux"], P["uy"]), Hat(P["x"], P["y"]))
    for bw in (8, 15):
        ou, od = est.kde_offset(P, bw); c[f"kde{bw}"] = est.fit_blocks(P, None, ou, od)
    return k, spec, s["n"], s["q"], r, c
if __name__ == "__main__":
    n = int(sys.argv[1])
    with Pool(4) as pool:
        for k, spec, n_, q, r, c in pool.imap_unordered(job, range(n)):
            print(f"k={k} n={n_} true th={spec['theta']} R={spec['R']} q={q:.3f} | REF th={r['theta']:+.3f} R={r['R']:.2f} q={r['q']:.3f} lk={r['logkappa']:.2f} t={r['t']:.0f}s  d=({r['theta']-spec['theta']:+.3f},{r['R']-spec['R']:+.2f},{r['q']-q:+.3f})")
            for m, v in c.items():
                print(f"      {m:8s} d=({v['theta']-spec['theta']:+.3f},{v['R']-spec['R']:+.2f},{v['q']-q:+.3f})")
            sys.stdout.flush()
