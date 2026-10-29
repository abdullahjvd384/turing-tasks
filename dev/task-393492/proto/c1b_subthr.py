"""C1 variant: sub-threshold triggering. Complete process m >= m0; catalogue records m >= md only (plus coda masking).
Attacks: naive ETAS with md as minimum (n_app), extrapolation of the naive fit to m0 (n_extrap)."""
import numpy as np, sys, time
from c1_etas import simulate, mask, fit, bvalue
seed = int(sys.argv[1]); alpha = float(sys.argv[2]); delta = float(sys.argv[3]); usemask = int(sys.argv[4])
rng = np.random.default_rng(seed)
m0 = 1.5; md = m0 + delta; b = 1.0
K = float(sys.argv[5]) if len(sys.argv) > 5 else 0.6 * (b - alpha) / b
mu, c, p, T = 1.0, 0.003, 1.15, 1500.0
t, m = simulate(mu, K, alpha, b, c, p, T, m0, rng)
rec = m >= md
if usemask:
    rec &= mask(t, m, 4.5, 0.75, 5.0)
n_true = K * b / (b - alpha)
print(f"seed {seed} alpha {alpha} delta {delta} mask {usemask}: complete {t.size}, recorded {rec.sum()}, n_true {n_true:.3f}", flush=True)
tr, mr = t[rec], m[rec]
pn, _ = fit(tr, mr, md, T)
bh = bvalue(mr, md)
napp = pn['K'] * bh / (bh - pn['alpha'])
next_ = pn['K'] * 10 ** ((bh - pn['alpha']) * delta) * bh / (bh - pn['alpha'])
print(f"  naive: n_app {napp:.3f}  n_extrap {next_:.3f}  b {bh:.3f} alpha {pn['alpha']:.3f} K {pn['K']:.4f} mu {pn['mu']:.3f} (true mu*10^-bd {mu*10**(-b*delta):.3f}) c {pn['c']:.4f} p {pn['p']:.3f}", flush=True)
