import sys, time
import numpy as np
from model2 import X, TREAD, simulate, trans
from ddcfit import Model, Fit, scen_bonus
name = sys.argv[1]; modes = sys.argv[2].split(","); seed = 1
rng = np.random.default_rng(seed)
N, T = 3000, 72
xs = np.arange(X)
lg = lambda mm, w: 1 / (1 + np.exp(-((mm - TREAD) / w)))
if name == "T1":
    c = 1.5 * xs + 70 * lg(3.0, 0.15); Rs = rng.choice([280., 650., 950.], N, p=[.15, .55, .30]); sigma, beta = 40., .97
    prog = dict(A=30, S=34, E=39, amount=150., max_tread=8.0)
elif name == "T2":
    c = 0.02 * xs ** 2.5; Rs = np.clip(np.exp(rng.normal(np.log(600), .45, N)), 300, 1500); sigma, beta = 35., .99
    prog = dict(A=30, S=34, E=39, amount=200., max_tread=3.0)
elif name == "T5":
    c = 0.8 * xs + 45 * (TREAD < 3.0 - 1e-9) + 0.05 * xs ** 2; Rs = np.where(rng.random(N) < .35, rng.normal(380, 30, N), rng.normal(800, 80, N)); sigma, beta = 30., .935
    prog = dict(A=30, S=34, E=39, amount=150., max_tread=3.2)
elif name == "T6":
    c = 2.2 * xs + 30 * lg(2.6, 0.3); Rs = rng.uniform(400, 1000, N); sigma, beta = 45., .99
    prog = dict(A=30, S=33, E=38, amount=200., max_tread=8.0)
c = c - c[0]
g = np.array([0.05, 0.2, 0.35, 0.25, 0.1, 0.05])
x, d = simulate(rng, N, T, c, Rs, sigma, beta, g, prog)
F = trans(g)
# new temporary programmes (announced at month 0 of the horizon): (lead, length, amount, max_tread)
NEW = [(2, 3, 150., 8.0), (6, 4, 200., 2.8), (1, 12, 120., 8.0)]
H = 24
def targets(m, th, wts):
    out = []
    V0, p0, Pm, _, _ = m.stationary(th, grad=False)
    pis, _ = m.stat_dist(Pm)
    base = (pis * p0).sum(1)
    for b in [dict(amount=150., max_tread=8.0), dict(amount=150., max_tread=2.6)]:
        V, p, Pm2, _, _ = m.stationary(th, bvec=scen_bonus(b, X), grad=False)
        pi2, _ = m.stat_dist(Pm2)
        out.append(wts @ (pi2 * p).sum(1) / (wts @ base) - 1)
    for lead, L, amt, mt in NEW:
        bon = [np.zeros(X) if t < lead else amt * (TREAD <= mt + 1e-9) for t in range(lead + L)]
        dummy = np.zeros(V0.shape + (m.nstruct,))
        wp = m.window(th, V0, dummy, bon)
        dist = pis.copy(); extra = 0.0
        for t in range(H):
            p = wp[t][0] if t < len(wp) else p0
            rep = (dist * p).sum(1)
            extra += wts @ (rep - base) / wts.sum()
            dist = np.einsum("kx,kxy->ky", dist, m.F[None] + p[:, :, None] * (m.B - m.F)[None])
        out.append(extra * 1000)            # net extra replacements per 1000 vans over 24 months
    return np.array(out)
grid = np.exp(np.linspace(np.log(250), np.log(1500), 14))
uniq, inv = np.unique(Rs, return_inverse=True)
mt = Model(X, F, Rgrid=uniq)
tth = np.concatenate([[np.log((beta - 0.9) / (0.995 - beta))], [np.log(sigma)], np.zeros(mt.J), np.zeros(len(uniq) - 1)])
# exact truth: evaluate targets with the true primitives through the same machinery
class TrueM(Model):
    pass
mt.M = np.eye(X)[:, :X]; 
def true_targets():
    m = Model(X, F, Rgrid=uniq, cform="free")
    # override unpack to return truth
    m.unpack = lambda th: (beta, 0.0, sigma, None, c, uniq, np.bincount(inv) / N)
    m._du = lambda th, sig, slopes, cc, R, bvec: (-cc / sig, -(R[:, None] - bvec[None, :]) / sig, np.zeros((X, m.nstruct)), np.zeros((len(R), X, m.nstruct)))
    return targets(m, None, np.bincount(inv).astype(float))
tt = true_targets()
print(f"[{name}] truth: perm_all {tt[0]:+.4f} perm_tgt {tt[1]:+.4f} net24 (per 1000 vans) " + " ".join(f"{v:+.1f}" for v in tt[2:]), flush=True)
opts = {"ref": dict(Rgrid=grid), "homog": dict(homog=True), "k2": dict(nfree=2), "quad": dict(Rgrid=grid, cform="quad"),
        "b95": dict(Rgrid=grid, beta=0.95), "b99": dict(Rgrid=grid, beta=0.99), "surprise": dict(Rgrid=grid, anticip="surprise")}
for mode in modes:
    m = Model(X, F, **opts[mode]); f = Fit(m, x, d, prog)
    t0 = time.time(); f.fit()
    e = targets(m, f.theta, f.post.sum(0))
    print(f"  {mode:8s} {time.time()-t0:4.0f}s err perm_all {e[0]-tt[0]:+.4f} perm_tgt {e[1]-tt[1]:+.4f} net24 " +
          " ".join(f"{a-b:+.1f}" for a, b in zip(e[2:], tt[2:])), flush=True)
