import sys, time
import numpy as np
from gen import simulate
from fit import build, fit_hmm, fit_const, fit_blocks, fit_smooth, lost, ZMAX
from run1 import report, blogis

def cfg(form, pat_med, pat_sd, days=30):
    lam = dict(levels=[0.25, 0.7, 1.4], dwell=[25.0, 15.0, 12.0],
               jump=[[0, .7, .3], [.6, 0, .4], [.5, .5, 0]], pi=[.45, .35, .2]) if form == "markov" else \
          dict(grid=list(np.exp(np.linspace(np.log(0.2), np.log(1.6), 8))), dwell=6.0, p_jump=0.15)
    return dict(days=days, T_open=600.0, c=4, form=form, lam=lam, b=blogis(7.0, 1.6, 0.05),
                service=lambda r: r.lognormal(np.log(5.5) - 0.18, 0.6),
                patience=(lambda r: r.lognormal(np.log(pat_med), pat_sd)) if pat_med > 0 else (lambda r: np.inf))

if __name__ == "__main__":
    form, seed, pm = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    c = cfg(form, pm, 0.7)
    rec, B, A = simulate(seed, c)
    J = len(rec); ns = int((rec[:, 5] == 0).sum())
    print(f"{form} pat {pm} seed {seed}: tickets {J} (no-shows {ns}), balked {B}, arrivals {A}", flush=True)
    for tc in (True, False):
        Tm, Mm, starts, nst = build(rec, c["T_open"], c["c"], c["days"], true_count=tc)
        if tc:
            print("time share by N (true):", np.round(Tm.sum(0)[:16] / Tm.sum(), 3))
        t0 = time.time()
        f = fit_hmm(Tm, Mm, starts, nst, K=5, iters=400)
        report(f"hmm5 {'TRUE' if tc else 'disp'}", f["beta"], f["lam_bar"], Tm, B, J, c["b"])
        print(f"  ({time.time()-t0:.0f}s, it {f['it']})", flush=True)
        if not tc:
            for h in (3.0, 6.0, 10.0):
                f = fit_smooth(Tm, Mm, starts, nst, h)
                report(f"smooth{h}", f["beta"], f["lam_bar"], Tm, B, J, c["b"])
