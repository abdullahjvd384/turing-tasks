import sys, json, time
import numpy as np
from model2 import X, TREAD, simulate, truth_changes, trans
from ddcfit import Model, Fit
seed = int(sys.argv[1]); modes = sys.argv[2].split(",")
truthname = sys.argv[3] if len(sys.argv) > 3 else "k3"
rng = np.random.default_rng(seed)
N, T = 3000, 72
xs = np.arange(X)
if truthname == "k3":
    c = 2.0 * xs + 60 / (1 + np.exp(-((3.2 - TREAD) / 0.3))); c = c - c[0]
    Rs = rng.choice([420., 600., 820.], size=N, p=[.3, .45, .25])
    sigma, beta = 45., 0.97
elif truthname == "logn":
    c = 0.08 * xs ** 2; c = c - c[0]
    Rs = np.clip(np.exp(rng.normal(np.log(600), 0.3, N)), 300, 1500)
    sigma, beta = 40., 0.985
elif truthname == "two":
    c = 1.0 * xs + 2.5 * np.maximum(xs - 20, 0) ** 1.5
    Rs = rng.choice([380., 760.], size=N, p=[.4, .6])
    sigma, beta = 50., 0.95
g = np.array([0.05, 0.2, 0.35, 0.25, 0.1, 0.05])
prog = dict(A=30, S=34, E=39, amount=150.0, max_tread=3.0)
scen = [dict(amount=100.0, max_tread=8.0), dict(amount=150.0, max_tread=2.4)]
x, d = simulate(rng, N, T, c, Rs, sigma, beta, g, prog)
base, tc = truth_changes(c, Rs, sigma, beta, g, scen)
F = trans(g)   # use true wear law for the prototype
print(f"[{truthname} seed {seed}] rate {d.mean():.4f} truth base {base:.4f} changes {np.round(tc, 4)}", flush=True)
grid = np.exp(np.linspace(np.log(250), np.log(1500), 14))
opts = {"ref": dict(Rgrid=grid), "homog": dict(homog=True), "beta95": dict(Rgrid=grid, beta=0.95),
        "beta99": dict(Rgrid=grid, beta=0.99), "quad": dict(Rgrid=grid, cform="quad"),
        "exoinit": dict(Rgrid=grid, init="exog"), "surprise": dict(Rgrid=grid, anticip="surprise"),
        "myopic": dict(Rgrid=grid, beta=1e-6, blo=0, bhi=1)}
for mode in modes:
    m = Model(X, F, **opts[mode])
    f = Fit(m, x, d, prog)
    t0 = time.time()
    r = f.fit()
    b, ch = f.predict(scen)
    beta_hat, _, sig, *_ = m.unpack(f.theta)
    print(f"  {mode:8s} nll {f.nll:10.1f} beta {beta_hat:.4f} sig {sig:6.2f} it {r.nit:4d} {time.time()-t0:5.0f}s "
          f"base {b:.4f} changes {np.round(ch, 4)} err {np.round(np.array(ch) - tc, 4)}", flush=True)
