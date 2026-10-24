import sys, time
import numpy as np
from model2 import X, TREAD, simulate, truth_changes, trans
from ddcfit import Model, Fit
name = sys.argv[1]; modes = sys.argv[2].split(","); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
rng = np.random.default_rng(seed)
N, T = 3000, 72
xs = np.arange(X)
lg = lambda mm, w: 1 / (1 + np.exp(-((mm - TREAD) / w)))
if name == "T1":
    c = 1.5 * xs + 70 * lg(3.0, 0.15); Rs = rng.choice([280., 650., 950.], N, p=[.15, .55, .30]); sigma, beta = 40., .97
    prog = dict(A=30, S=34, E=39, amount=150., max_tread=8.0); scen = [dict(amount=200., max_tread=8.0), dict(amount=200., max_tread=2.6)]
elif name == "T2":
    c = 0.25 * xs ** 2.0 * 0 + 0.02 * xs ** 2.5; Rs = np.clip(np.exp(rng.normal(np.log(600), .45, N)), 300, 1500); sigma, beta = 35., .99
    prog = dict(A=30, S=34, E=39, amount=200., max_tread=3.0); scen = [dict(amount=120., max_tread=8.0), dict(amount=250., max_tread=2.2)]
elif name == "T3":
    c = 1.0 * xs + 0.12 * xs ** 2; Rs = rng.choice([350., 1000.], N); sigma, beta = 55., .93
    prog = dict(A=30, S=34, E=39, amount=200., max_tread=3.4); scen = [dict(amount=250., max_tread=8.0), dict(amount=150., max_tread=2.8)]
elif name == "T4":
    c = 0.5 * xs + 90 * lg(3.4, 0.4); Rs = rng.uniform(400, 1100, N); sigma, beta = 45., .985
    prog = dict(A=30, S=34, E=39, amount=120., max_tread=8.0); scen = [dict(amount=150., max_tread=8.0), dict(amount=300., max_tread=2.0)]
c = c - c[0]
g = np.array([0.05, 0.2, 0.35, 0.25, 0.1, 0.05])
x, d = simulate(rng, N, T, c, Rs, sigma, beta, g, prog)
base, tc = truth_changes(c, Rs, sigma, beta, g, scen)
F = trans(g)
forced = (d[x == X - 1]).sum() / d.sum()
print(f"[{name}] rate {d.mean():.4f} forced share {forced:.3f} mean tread at repl {TREAD[x[d == 1]].mean():.2f} truth {np.round(tc, 4)}", flush=True)
grid = np.exp(np.linspace(np.log(250), np.log(1500), 14))
bfix = 0.99 if beta < 0.97 else 0.95
opts = {"ref": dict(Rgrid=grid), "homog": dict(homog=True), "k2": dict(nfree=2), "quad": dict(Rgrid=grid, cform="quad"),
        "bfix": dict(Rgrid=grid, beta=bfix), "exoinit": dict(Rgrid=grid, init="exog"),
        "surprise": dict(Rgrid=grid, anticip="surprise"), "myopic": dict(Rgrid=grid, beta=1e-6, blo=0, bhi=1)}
for mode in modes:
    m = Model(X, F, **opts[mode]); f = Fit(m, x, d, prog)
    t0 = time.time(); r = f.fit(); b, ch = f.predict(scen)
    bh, _, sg, *_ = m.unpack(f.theta)
    print(f"  {mode:8s} nll {f.nll:10.1f} beta {bh:.4f} sig {sg:6.2f} {time.time()-t0:5.0f}s changes {np.round(ch, 4)} "
          f"err {np.round(np.array(ch) - tc, 4)}", flush=True)
