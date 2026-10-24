import numpy as np
from model2 import X, TREAD, simulate, trans
from ddcfit import Model, Fit
rng = np.random.default_rng(3); N, T = 300, 50; xs = np.arange(X)
c = 2.0*xs + 60/(1+np.exp(-((3.2-TREAD)/0.3))); c = c-c[0]
Rs = rng.choice([420., 600., 820.], size=N, p=[.3,.45,.25]); g = np.array([.05,.2,.35,.25,.1,.05])
prog = dict(A=30, S=34, E=39, amount=150., max_tread=3.)
x, d = simulate(rng, N, T, c, Rs, 45., .97, g, prog)
m = Model(X, trans(g), nfree=2); f = Fit(m, x, d, prog)
th = m.init_theta() + rng.normal(0, 0.3, m.ntheta)
v, gr = f.value_and_grad(th)
fd = np.array([(f.value_and_grad(th + e)[0] - f.value_and_grad(th - e)[0]) / 2e-6 for e in np.eye(len(th)) * 1e-6])
print("nfree=2 max rel err", np.max(np.abs(fd - gr) / (np.abs(fd) + 1e-3)).round(5))
