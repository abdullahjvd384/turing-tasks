import sys, time
import numpy as np
from gen import simulate
from fit import build, fit_hmm, fit_const, fit_blocks, fit_smooth, lost, ZMAX


def blogis(n50, s, floor):
    return lambda n: max(floor, 1.0 / (1.0 + np.exp((n - n50) / s)))


def cfg_markov(days=25):
    return dict(days=days, T_open=480.0, c=3, form="markov",
                lam=dict(levels=[0.5, 1.6, 3.8], dwell=[10.0, 6.0, 5.0],
                         jump=[[0, .7, .3], [.6, 0, .4], [.5, .5, 0]], pi=[.5, .3, .2]),
                b=blogis(5.0, 1.3, 0.05),
                service=lambda r: r.lognormal(np.log(1.45) - 0.18, 0.6),
                patience=lambda r: np.inf)


def cfg_bursts(days=25):
    return dict(days=days, T_open=480.0, c=3, form="bursts",
                lam=dict(p_on0=0.2, burst_level=4.0, burst_sd=0.25, burst_shape=4.0, burst_mean=5.0,
                         base_level=0.9, base_sd=0.35, gap_shape=2.0, gap_mean=14.0),
                b=blogis(4.0, 1.5, 0.05),
                service=lambda r: r.lognormal(np.log(1.45) - 0.18, 0.6),
                patience=lambda r: np.inf)


def report(name, beta, lam_bar, Tm, B, J, bfun):
    Lh = lost(Tm, lam_bar, beta)
    Lfrac_h = Lh / (Lh + J)
    Lfrac = B / (B + J)
    bt = np.array([bfun(n) for n in range(ZMAX + 1)])
    errs = beta[1:12] - bt[:11]
    print(f"{name:14s} L {Lfrac_h:.4f} (true {Lfrac:.4f}, err {Lfrac_h - Lfrac:+.4f})  b-err n=0..10:",
          " ".join(f"{e:+.2f}" for e in errs))


if __name__ == "__main__":
    which = sys.argv[1]
    seed = int(sys.argv[2])
    cfg = cfg_markov() if which == "markov" else cfg_bursts()
    t0 = time.time()
    rec, B, A = simulate(seed, cfg)
    J = len(rec)
    print(f"{which} seed {seed}: tickets {J}, balked {B}, arrivals {A}, sim {time.time()-t0:.1f}s")
    Tm, Mm, starts, nst = build(rec, cfg["T_open"], cfg["c"], cfg["days"])
    print("time share by z:", np.round(Tm.sum(0)[:14] / Tm.sum(), 3))
    bt = np.array([cfg["b"](n) for n in range(ZMAX + 1)])
    print("true b:", np.round(bt[:11], 3))
    t0 = time.time()
    for K in (6,):
        f = fit_hmm(Tm, Mm, starts, nst, K=K)
        print(f"hmm K={K} {time.time()-t0:.1f}s it {f['it']} lam {np.round(np.sort(f['lam']),2)}")
        report(f"hmm{K}", f["beta"], f["lam_bar"], Tm, B, J, cfg["b"])
    f = fit_hmm(Tm, Mm, starts, nst, K=2)
    report("hmm2", f["beta"], f["lam_bar"], Tm, B, J, cfg["b"])
    f = fit_const(Tm, Mm)
    report("const", f["beta"], f["lam_bar"], Tm, B, J, cfg["b"])
    for W in (1, 2, 5, 15):
        f = fit_blocks(Tm, Mm, nst, int(W * 12))
        report(f"block{W}m", f["beta"], f["lam_bar"], Tm, B, J, cfg["b"])
    for h in (1, 2, 4, 8):
        f = fit_smooth(Tm, Mm, starts, nst, h)
        report(f"smooth{h}m", f["beta"], f["lam_bar"], Tm, B, J, cfg["b"])
