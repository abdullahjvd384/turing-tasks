import os, sys, time, json
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool

SPECS = [
    dict(W=400, H=250, buf=15, beta=0.05, cell_area=1500, lsd=0.7, rock_frac=0.06, uns_frac=0.08, h=0.8, R=6.0, theta=-1.0),
    dict(W=400, H=250, buf=15, beta=0.07, cell_area=2500, lsd=0.6, rock_frac=0.05, uns_frac=0.10, h=1.0, R=5.0, theta=-1.5),
    dict(W=400, H=250, buf=15, beta=0.04, cell_area=1000, lsd=0.8, rock_frac=0.07, uns_frac=0.06, h=0.6, R=8.0, theta=-0.7),
    dict(W=400, H=250, buf=15, beta=0.06, cell_area=2000, lsd=0.7, rock_frac=0.06, uns_frac=0.08, h=0.9, R=7.0, theta=-1.2),
]

def job(k):
    import gen, est
    spec = SPECS[k % 4]
    t0 = time.time()
    s = gen.simulate(spec, 100 + k, sweeps=150)
    P = est.prep(s["x"], s["y"], spec["W"], spec["H"], s["rocks"], s["uns"])
    def Hat(px, py):
        ix = ((px - s["X0"]) / gen.RES).astype(int); iy = ((py - s["Y0"]) / gen.RES).astype(int)
        return np.log(np.maximum(s["Hr"][ix, iy], 1e-12))
    out = dict(k=k, true=dict(R=spec["R"], theta=spec["theta"], q=s["q"]), n=s["n"], hhat=P["hhat"])
    out["homog"] = est.fit_blocks(P, None)
    for b in (20, 40):
        out[f"block{b}"] = est.fit_blocks(P, b)
    for bw in (8, 20):
        ou, od = est.kde_offset(P, bw)
        out[f"kde{bw}"] = est.fit_blocks(P, None, ou, od)
    out["oracleH"] = est.fit_blocks(P, None, Hat(P["ux"], P["uy"]), Hat(P["x"], P["y"]))
    t1 = time.time()
    out["gmrf"] = est.fit_gmrf(P)
    out["t_gmrf"] = time.time() - t1
    out["t"] = time.time() - t0
    return out

if __name__ == "__main__":
    ks = list(range(int(sys.argv[1]) if len(sys.argv) > 1 else 4))
    with Pool(4) as pool:
        for o in pool.imap_unordered(job, ks):
            tr = o["true"]
            print(f"k={o['k']} n={o['n']} hhat={o['hhat']:.2f} true R={tr['R']} th={tr['theta']} q={tr['q']:.3f}  t={o['t']:.0f}s gmrf {o['t_gmrf']:.0f}s")
            for m in ("homog", "block20", "block40", "kde8", "kde20", "oracleH", "gmrf"):
                r = o[m]
                print(f"   {m:8s} R={r['R']:.2f} th={r['theta']:+.3f} q={r['q']:.3f}   dth={r['theta']-tr['theta']:+.3f} dR={r['R']-tr['R']:+.2f} dq={r['q']-tr['q']:+.3f}")
            sys.stdout.flush()
            json.dump(o, open(f"out_run1_{o['k']}.json", "w"), default=float)
