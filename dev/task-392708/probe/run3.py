import os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from multiprocessing import Pool
from run2 import SPECS
from scipy.optimize import minimize

def kde_slope(est, P, bw):
    """log-KDE offset with a free slope b and constant (profile over R grid, theta)."""
    ou, od = est.kde_offset(P, bw)
    Bd, Bu = P["Bd"], P["Bu"]
    best = None
    for R in est.RGRID:
        Sd, Su = est.S_vals(P, R)
        def nl(v):
            th, b = v
            lin = b * ou[Bu] + th * Su[Bu]
            c = np.log(Bd.sum() / (P["wq"] * np.exp(lin).sum()))
            return -((b * od[Bd] + th * Sd[Bd]).sum() + Bd.sum() * c - Bd.sum())
        r = minimize(nl, [-0.8, 1.0], method="Nelder-Mead")
        if best is None or -r.fun > best[0]:
            best = (-r.fun, R, r.x)
    _, R, (th, b) = best
    Sd, Su = est.S_vals(P, R)
    c = np.log(Bd.sum() / (P["wq"] * np.exp(b * ou[Bu] + th * Su[Bu]).sum()))
    Lam = (P["wq"] * np.exp(c + b * ou)).sum()
    return dict(R=R, theta=th, q=1 - len(P["x"]) / Lam, b=b)

def job(k):
    import gen, est
    spec = SPECS[k % 4]
    s = gen.simulate(spec, 200 + k, sweeps=150)
    P = est.prep(s["x"], s["y"], spec["W"], spec["H"], s["rocks"], s["uns"])
    est.RGRID = np.arange(3.0, 8.01, 0.25)
    c = {}
    for b in (20, 30, 60):
        c[f"block{b}"] = est.fit_blocks(P, b)
    for bw in (4, 6, 10):
        ou, od = est.kde_offset(P, bw); c[f"kde{bw}"] = est.fit_blocks(P, None, ou, od)
    for bw in (8, 15):
        c[f"kdeslope{bw}"] = kde_slope(est, P, bw)
    # unsurveyed blocks treated as rock (no trees there, no border correction around them)
    P2 = est.prep(s["x"], s["y"], spec["W"], spec["H"], np.r_[s["rocks"]], np.zeros((0, 4)))
    ux, uy = P2["ux"], P2["uy"]
    keep = ~est.in_rects(ux, uy, s["uns"])
    # rebuild with the unsurveyed area removed from the dummy grid but no border padding around it
    import ref
    D = ref.Data(s["x"], s["y"], spec["W"], spec["H"], s["rocks"], s["uns"])
    return k, spec, s["q"], c

if __name__ == "__main__":
    with Pool(4) as pool:
        for k, spec, q, c in pool.imap_unordered(job, range(8)):
            print(f"k={k} th={spec['theta']} R={spec['R']} q={q:.3f} cell={spec['cell_area']} lsd={spec['lsd']}")
            for m, v in c.items():
                print(f"      {m:11s} d=({v['theta']-spec['theta']:+.3f},{v['R']-spec['R']:+.2f},{v['q']-q:+.3f})" + (f" b={v['b']:.2f}" if 'b' in v else ""))
            sys.stdout.flush()
