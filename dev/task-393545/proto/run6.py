"""latent tread between inspections: naive handlings vs full-state reference (upper bound on precision)"""
import sys, time
import numpy as np
from model2 import X, TREAD, simulate, trans, stationary, stat_dist
from ddcfit import Model, Fit, scen_bonus
name = sys.argv[1]; modes = sys.argv[2].split(","); q = float(sys.argv[3])
rng = np.random.default_rng(7)
N, T = 3000, 72
xs = np.arange(X)
lg = lambda mm, w: 1 / (1 + np.exp(-((mm - TREAD) / w)))
if name == "T1":
    c = 1.5 * xs + 70 * lg(3.0, 0.15); Rs = rng.choice([280., 650., 950.], N, p=[.15, .55, .30]); sigma, beta = 40., .97
    prog = dict(A=30, S=34, E=39, amount=150., max_tread=8.0); scen = [dict(amount=150., max_tread=8.0), dict(amount=150., max_tread=2.6)]
elif name == "T2":
    c = 0.02 * xs ** 2.5; Rs = np.clip(np.exp(rng.normal(np.log(600), .45, N)), 300, 1500); sigma, beta = 35., .99
    prog = dict(A=30, S=34, E=39, amount=200., max_tread=3.0); scen = [dict(amount=120., max_tread=8.0), dict(amount=150., max_tread=2.6)]
c = c - c[0]
g = np.array([0.05, 0.2, 0.35, 0.25, 0.1, 0.05])
x, d = simulate(rng, N, T, c, Rs, sigma, beta, g, prog)
F = trans(g)
insp = rng.random((N, T)) < q
insp[:, 0] = True
known = insp | (d == 1)
def metrics(cc, R, sg, bt, wts):
    def fleet(b):
        V, p1 = stationary(cc, R, sg, bt, F, b)
        pis = np.array([stat_dist(p1[k], F) for k in range(len(R))])
        return wts @ (pis * p1).sum(1) / wts.sum()
    r0 = fleet(None)
    return np.array([fleet(scen_bonus(s, X)) / r0 - 1 for s in scen])
uniq, inv = np.unique(Rs, return_inverse=True)
tm = metrics(c, uniq, sigma, beta, np.bincount(inv).astype(float))
# naive imputation: linear interpolation of the state within a cycle between known months
xi = x.copy()
mean_inc = (np.arange(len(g)) * g).sum()
for i in range(N):
    t = 0
    kn = np.where(known[i])[0]
    for a, b in zip(kn[:-1], kn[1:]):
        xa = x[i, a]
        if d[i, a] == 1:           # replaced at a: next state starts from 0 + increment
            start, xa_ = a + 1, mean_inc
            if b == a + 1:
                continue
            xb = x[i, b]
            for tt in range(a + 1, b):
                xi[i, tt] = int(round(xa_ + (xb - xa_) * (tt - a - 1) / max(b - a - 1, 1)))
        else:
            xb = x[i, b]
            for tt in range(a + 1, b):
                xi[i, tt] = int(round(xa + (xb - xa) * (tt - a) / (b - a)))
    last = kn[-1]
    for tt in range(last + 1, T):
        xi[i, tt] = min(X - 1, int(round((0 if d[i, last] else x[i, last]) + mean_inc * (tt - last))))
xi = np.clip(xi, 0, X - 1)
print(f"[{name} q={q}] imputation exact share {(xi == x).mean():.3f} mean |err| {np.abs(xi - x).mean():.2f} states; truth {np.round(tm, 4)}", flush=True)
grid = np.exp(np.linspace(np.log(250), np.log(1500), 14))
for mode in modes:
    m = Model(X, F, Rgrid=grid)
    if mode == "full":
        f = Fit(m, x, d, prog)
    elif mode == "impute":
        f = Fit(m, xi, d, prog)
    elif mode == "observed_only":          # drop months whose tread is not recorded
        f = Fit(m, x, d, prog)
        # rebuild counts with known months only
        idx = np.arange(N); out = np.ones(T, bool); out[prog["A"]:prog["E"] + 1] = False
        f.n1[:] = 0; f.n0[:] = 0
        for t in np.where(out)[0]:
            sel = known[:, t]
            np.add.at(f.n1, (idx[sel], x[sel, t]), d[sel, t]); np.add.at(f.n0, (idx[sel], x[sel, t]), 1 - d[sel, t])
        # window months: unknown months contribute nothing -> set to forced state X-1 with d=1 (log p = 0)
        for j in range(f.xw.shape[1]):
            sel = ~known[:, prog["A"] + j]
            f.xw[sel, j] = X - 1; f.dw[sel, j] = 1
    t0 = time.time(); f.fit()
    bh, _, sg, _, cc, R, w = m.unpack(f.theta)
    em = metrics(cc, R, sg, bh, f.post.sum(0))
    print(f"  {mode:14s} beta {bh:.4f} sig {sg:6.2f} {time.time()-t0:5.0f}s est {np.round(em, 4)} err {np.round(em - tm, 4)}", flush=True)
