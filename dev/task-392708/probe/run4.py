import os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
from run2 import SPECS

def job(args):
    k, qf = args
    import gen, est
    spec = dict(SPECS[k % 4], quad_frac=qf)
    s = gen.simulate(spec, 300 + k, sweeps=150)
    est.RGRID = np.arange(3.0, 8.01, 0.25)
    def Hat(px, py):
        ix = ((px - s["X0"]) / gen.RES).astype(int); iy = ((py - s["Y0"]) / gen.RES).astype(int)
        return np.log(np.maximum(s["Hr"][ix, iy], 1e-12))
    out = {}
    for name, rm in (("border", None), ("noborder", 0.0)):
        if rm is None:
            P = est.prep(s["x"], s["y"], spec["W"], spec["H"], s["rocks"], s["uns"])
        else:
            P = est.prep(s["x"], s["y"], spec["W"], spec["H"], s["rocks"], s["uns"], rmax=10.0)
            # no border correction around unsurveyed blocks: rebuild B with only the plot edge
            cx = P["ux"]; cy = P["uy"]
            P["Bu"] = (cx >= 10) & (cx < spec["W"] - 10) & (cy >= 10) & (cy < spec["H"] - 10)
            P["Bd"] = (P["x"] >= 10) & (P["x"] < spec["W"] - 10) & (P["y"] >= 10) & (P["y"] < spec["H"] - 10)
        out["oracleH_" + name] = est.fit_blocks(P, None, Hat(P["ux"], P["uy"]), Hat(P["x"], P["y"]))
        ou, od = est.kde_offset(P, 6); out["kde6_" + name] = est.fit_blocks(P, None, ou, od)
        out["nB"] = int(P["Bd"].sum())
    return k, qf, spec, s["q"], s["n"], out

if __name__ == "__main__":
    jobs = [(k, qf) for qf in (0.0, 0.45) for k in range(8)]
    with Pool(4) as pool:
        for k, qf, spec, q, n, out in pool.imap(job, jobs):
            print(f"k={k} quad_frac={qf} th={spec['theta']} q={q:.3f} n={n} nB={out.pop('nB')}  " + "  ".join(
                f"{m}=({v['theta']-spec['theta']:+.3f},{v['q']-q:+.3f})" for m, v in out.items()))
            sys.stdout.flush()
