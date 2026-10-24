import sys, time
import numpy as np
from gen import simulate
from fit import build, fit_hmm, fit_const, fit_blocks, fit_smooth, lost, ZMAX
from run1 import cfg_markov, cfg_bursts, report

if __name__ == "__main__":
    which, seed, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    cfg = cfg_markov() if which == "markov" else cfg_bursts()
    if mode == "renege":
        cfg["patience"] = lambda r: r.lognormal(np.log(10.0), 0.7)
    rec, B, A = simulate(seed, cfg)
    J = len(rec)
    ns = int((rec[:, 5] == 0).sum())
    print(f"{which} {mode} seed {seed}: tickets {J} (no-shows {ns}), balked {B}, arrivals {A}", flush=True)
    if mode == "sweep":
        Tm, Mm, starts, nst = build(rec, cfg["T_open"], cfg["c"], cfg["days"])
        t0 = time.time()
        f = fit_hmm(Tm, Mm, starts, nst, K=6)
        print(f"hmm6 {time.time()-t0:.1f}s it {f['it']}")
        report("hmm6", f["beta"], f["lam_bar"], Tm, B, J, cfg["b"])
        for K in (3, 4):
            f = fit_hmm(Tm, Mm, starts, nst, K=K)
            report(f"hmm{K}", f["beta"], f["lam_bar"], Tm, B, J, cfg["b"])
        for W in (3, 4, 6, 8, 10, 12, 20, 30):
            f = fit_blocks(Tm, Mm, nst, max(1, int(round(W / 0.25))))
            report(f"block{W}m", f["beta"], f["lam_bar"], Tm, B, J, cfg["b"])
        for h in (2.0, 2.5, 3.0, 3.5, 5.0, 6.0):
            f = fit_smooth(Tm, Mm, starts, nst, h)
            report(f"smooth{h}m", f["beta"], f["lam_bar"], Tm, B, J, cfg["b"])
    else:
        for tc in (True, False):
            Tm, Mm, starts, nst = build(rec, cfg["T_open"], cfg["c"], cfg["days"], true_count=tc)
            t0 = time.time()
            f = fit_hmm(Tm, Mm, starts, nst, K=6)
            report(f"hmm6 {'TRUE' if tc else 'disp'}", f["beta"], f["lam_bar"], Tm, B, J, cfg["b"])
            print(f"  ({time.time()-t0:.0f}s, it {f['it']})", flush=True)
