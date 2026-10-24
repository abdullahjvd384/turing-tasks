import numpy as np, time
from model2 import X, TREAD, simulate, trans
from ddcfit import Model, Fit
rng = np.random.default_rng(3); N, T = 400, 60; xs = np.arange(X)
c = 2.0*xs + 60/(1+np.exp(-((3.2-TREAD)/0.3))); c = c-c[0]
Rs = rng.choice([420., 600., 820.], size=N, p=[.3,.45,.25]); g = np.array([.05,.2,.35,.25,.1,.05])
prog = dict(A=30, S=34, E=39, amount=150., max_tread=3.)
x, d = simulate(rng, N, T, c, Rs, 45., .97, g, prog)
F = trans(g)
for kw in [dict(Rgrid=np.exp(np.linspace(np.log(250), np.log(1200), 6))), dict(homog=True),
           dict(Rgrid=[400, 700], beta=0.95), dict(Rgrid=[400, 700], anticip="surprise"), dict(Rgrid=[400, 700], init="exog"),
           dict(Rgrid=[400, 700], cform="quad")]:
    m = Model(X, F, **kw)
    f = Fit(m, x, d, prog)
    th = m.init_theta() + rng.normal(0, 0.3, m.ntheta)
    v, gr = f.value_and_grad(th)
    fd = np.zeros_like(th)
    for i in range(len(th)):
        e = np.zeros_like(th); e[i] = 1e-6
        f._V0 = None
        fd[i] = (f.value_and_grad(th + e)[0] - f.value_and_grad(th - e)[0]) / 2e-6
    print({k: (v if not isinstance(v, (list, np.ndarray)) else len(v)) for k, v in kw.items()},
          "max rel err", np.max(np.abs(fd - gr) / (np.abs(fd) + 1e-3)).round(6))
t0 = time.time()
m = Model(X, F, Rgrid=np.exp(np.linspace(np.log(250), np.log(1200), 12)))
x, d = simulate(rng, 3000, 72, c, rng.choice([420., 600., 820.], size=3000, p=[.3,.45,.25]), 45., .97, g, prog)
f = Fit(m, x, d, prog); th = m.init_theta()
t0 = time.time()
for _ in range(10): f.value_and_grad(th)
print("eval+grad ms (N=3000, K=12):", (time.time()-t0)*100)
