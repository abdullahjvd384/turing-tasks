import sys, time, json
import numpy as np
from model2 import X, TREAD, simulate, trans, rates, stationary, stat_dist, bonus_vec
from ddcfit import Model, Fit, scen_bonus
name = sys.argv[1]; modes = sys.argv[2].split(","); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
rng = np.random.default_rng(seed)
N, T = 3000, 72
xs = np.arange(X)
lg = lambda mm, w: 1 / (1 + np.exp(-((mm - TREAD) / w)))
W = TREAD < 3.0 - 1e-9          # worn months
if name == "T1":
    c = 1.5 * xs + 70 * lg(3.0, 0.15); Rs = rng.choice([280., 650., 950.], N, p=[.15, .55, .30]); sigma, beta = 40., .97
    prog = dict(A=30, S=34, E=39, amount=150., max_tread=8.0); scen = [dict(amount=150., max_tread=8.0), dict(amount=150., max_tread=2.6)]
elif name == "T2":
    c = 0.02 * xs ** 2.5; Rs = np.clip(np.exp(rng.normal(np.log(600), .45, N)), 300, 1500); sigma, beta = 35., .99
    prog = dict(A=30, S=34, E=39, amount=200., max_tread=3.0); scen = [dict(amount=120., max_tread=8.0), dict(amount=150., max_tread=2.6)]
elif name == "T5":   # insurance surcharge step below 3.0 mm, bimodal costs, impatient
    c = 0.8 * xs + 45 * (TREAD < 3.0 - 1e-9) + 0.05 * xs ** 2; Rs = np.where(rng.random(N) < .35, rng.normal(380, 30, N), rng.normal(800, 80, N)); sigma, beta = 30., .935
    prog = dict(A=30, S=34, E=39, amount=150., max_tread=3.2); scen = [dict(amount=120., max_tread=8.0), dict(amount=150., max_tread=2.6)]
elif name == "T6":   # smooth costs, uniform R, patient
    c = 2.2 * xs + 30 * lg(2.6, 0.3); Rs = rng.uniform(400, 1000, N); sigma, beta = 45., .99
    prog = dict(A=30, S=33, E=38, amount=200., max_tread=8.0); scen = [dict(amount=150., max_tread=8.0), dict(amount=200., max_tread=2.4)]
c = c - c[0]
g = np.array([0.05, 0.2, 0.35, 0.25, 0.1, 0.05])
x, d = simulate(rng, N, T, c, Rs, sigma, beta, g, prog)
F = trans(g)
def metrics(cc, R, sg, bt, wts):
    out = {}
    def fleet(b):
        V, p1 = stationary(cc, R, sg, bt, F, b)
        pis = np.array([stat_dist(p1[k], F) for k in range(len(R))])
        return wts @ (pis * p1).sum(1) / wts.sum(), wts @ pis[:, W].sum(1) / wts.sum()
    r0, w0 = fleet(None); rA, wA = fleet(scen_bonus(scen[0], X)); rB, wB = fleet(scen_bonus(scen[1], X))
    return np.array([rA / r0 - 1, rB / r0 - 1, w0, wB, wB - w0])
uniq, inv = np.unique(Rs, return_inverse=True)
tm = metrics(c, uniq, sigma, beta, np.bincount(inv).astype(float))
print(f"[{name}] rate {d.mean():.4f} forced {(d[x == X-1]).sum()/d.sum():.3f} worn-share obs {W[x].mean():.3f} truth "
      f"[chgA chgB worn0 wornB dworn] {np.round(tm, 4)}", flush=True)
grid = np.exp(np.linspace(np.log(250), np.log(1500), 14))
bfix = 0.99 if beta < 0.97 else 0.95
opts = {"ref": dict(Rgrid=grid), "homog": dict(homog=True), "k2": dict(nfree=2), "quad": dict(Rgrid=grid, cform="quad"),
        "bfix": dict(Rgrid=grid, beta=bfix), "surprise": dict(Rgrid=grid, anticip="surprise"),
        "myopic": dict(Rgrid=grid, beta=1e-6, blo=0, bhi=1)}
for mode in modes:
    m = Model(X, F, **opts[mode]); f = Fit(m, x, d, prog)
    t0 = time.time(); r = f.fit()
    bh, _, sg, _, cc, R, w = m.unpack(f.theta)
    em = metrics(cc, R, sg, bh, f.post.sum(0))
    print(f"  {mode:8s} beta {bh:.4f} sig {sg:6.2f} {time.time()-t0:5.0f}s est {np.round(em, 4)} err {np.round(em - tm, 4)}", flush=True)
