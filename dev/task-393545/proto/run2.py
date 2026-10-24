import sys, json, time
import numpy as np
from model2 import X, TREAD, simulate, truth_changes
from est2 import Data, fit, predict
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
N, T = 3000, 72
xs = np.arange(X)
# kinked cost: fuel + puncture risk rising below 3 mm
c = 2.0 * xs + 60.0 / (1 + np.exp(-(TREAD[::-1][::-1] * 0 + (3.2 - TREAD) / 0.3)))
c = c - c[0]
Rs = rng.choice([420.0, 600.0, 820.0], size=N, p=[0.3, 0.45, 0.25])
sigma, beta = 45.0, 0.97
g = np.array([0.05, 0.2, 0.35, 0.25, 0.1, 0.05])
prog = dict(A=30, S=34, E=39, amount=150.0, max_tread=3.0)
scen = [dict(amount=100.0, max_tread=8.0), dict(amount=150.0, max_tread=2.4)]
x, d = simulate(rng, N, T, c, Rs, sigma, beta, g, prog)
base, tc = truth_changes(c, Rs, sigma, beta, g, scen)
print("replacements per van-month", d.mean().round(4), "truth base", round(base, 4), "changes", np.round(tc, 4), flush=True)
D = Data(x, d, prog)
grid = np.exp(np.linspace(np.log(250), np.log(1200), 12))
mode = sys.argv[2] if len(sys.argv) > 2 else "ref"
opts = {"ref": dict(Rgrid=grid), "homog": dict(homog=True), "beta95": dict(Rgrid=grid, beta=0.95),
        "beta99": dict(Rgrid=grid, beta=0.99), "quad": dict(Rgrid=grid, cform="quad"),
        "exoinit": dict(Rgrid=grid, init="exog"), "surprise": dict(Rgrid=grid, anticip="surprise"),
        "myopic": dict(Rgrid=grid, beta=0.0)}
opt = opts[mode]
t0 = time.time()
res = fit(D, opt)
b, ch = predict(D, opt, res, scen)
print(f"{mode}: nll {res['nll']:.1f} beta {res['beta']:.4f} sigma {res['sigma']:.2f} secs {res['secs']:.0f} nit {res['nit']} "
      f"base {b:.4f} changes {np.round(ch, 4)} err {np.round(np.array(ch) - tc, 4)}", flush=True)
