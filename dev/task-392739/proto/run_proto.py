import sys, time, json
import numpy as np
from scipy.optimize import minimize
from core import *
from fit import *

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
rng = np.random.default_rng(seed)
K = 3
alpha = np.array([0.70, 0.25, 0.05]); Q = np.array([[-0.10, 0.07, 0.03], [0.05, -0.09, 0.04], [0.02, 0.06, -0.08]])
h = np.array([0.10, 0.02, 0.004]); d = np.array([0.005, 0.02, 0.05]); mu = np.array([3.0, 1.5, 0.0]); sigma = 0.6
W, delta, n = 24.0, 3.0, 4000
truth = quantiles_inc([0.1, 0.5, 0.9], alpha, Q, h)
print("truth", truth, "beta", entry_law(alpha, Q, h), "pi", stationary(Q))
t0 = time.time()
recs = simulate_cohort(rng, n, alpha, Q, h, d, mu, sigma, W, delta)
print("simulated", time.time() - t0, "s; kinds:", np.unique([r[2] for r in recs], return_counts=True))
tau = [r[1] for r in recs]; kind = [{"event": 0, "dropout": 1, "censored": 2}[r[2]] for r in recs]
ids = np.concatenate([[i] * len(r[3]) for i, r in enumerate(recs)]); vj = np.concatenate([np.arange(len(r[3])) for r in recs])
yv = np.concatenate([r[4] for r in recs])
D = Data(tau, kind, (ids, vj, yv), W, delta)
th_true = np.concatenate([np.log(alpha[1:] / alpha[0]), np.log([Q[i, j] for i in range(K) for j in range(K) if i != j]),
                          np.log(h), np.log(d), mu, [np.log(sigma)]])
print("nll at truth", negloglik(th_true, D, K))
def rel(q): return (np.asarray(q) / truth - 1).round(4).tolist()
for K_ in (2, 3):
    r = fit(D, K_, "reference", label="ref")
    q = predict(r.x, K_, "reference", "alpha")
    print(f"reference K={K_}: nll {r.fun:.2f} q {q.round(3)} rel {rel(q)}", flush=True)
r = fit(D, 3, "free", label="free")
print("free_entry_prevalent:", rel(predict(r.x, 3, "free", "entry")), " free_entry_stationary:", rel(predict(r.x, 3, "free", "stationary")), "nll", r.fun, flush=True)
r = fit(D, 3, "free", label="static", static=True, polish=False)
print("static_classes:", rel(predict(r.x, 3, "free", "entry", static=True)), "nll", r.fun, flush=True)
r = fit(D, 3, "reference", label="nodrop", ignore_dropout=True, polish=False)
print("ignore_dropout:", rel(predict(r.x, 3, "reference", "alpha")), "nll", r.fun, flush=True)
r = fit(D, 3, "free", label="nomarker", no_marker=True, polish=False)
print("marker_free stationary:", rel(predict(r.x, 3, "free", "stationary")), "prevalent:", rel(predict(r.x, 3, "free", "entry")), flush=True)
def nll_stat(th):
    a, Q_, h_, d_, mu_, s_ = unpack(th, 3, "free")
    pi = stationary(Q_)
    th2 = th.copy(); th2[:2] = np.log(np.maximum(pi[1:], 1e-12) / max(pi[0], 1e-12))
    return negloglik(th2, D, 3, "free")
best = None
for x0 in starts(D, 3, "free")[:3]:
    res = lbfgs(nll_stat, x0)
    if best is None or res.fun < best.fun: best = res
print("stationary_entry:", rel(predict(best.x, 3, "free", "stationary")), "nll", best.fun, flush=True)
tau_ = D.tau; ev = (D.kind == 0)
def wnll(p):
    k, lam = np.exp(p)
    return -(ev * (np.log(k / lam) + (k - 1) * np.log(tau_ / lam)) - (tau_ / lam) ** k).sum()
w = minimize(wnll, [0.0, np.log(20)], method="Nelder-Mead")
k, lam = np.exp(w.x)
print("residual_weibull:", rel(lam * (-np.log(1 - np.array([0.1, 0.5, 0.9]))) ** (1 / k)))
print("TOTAL", time.time() - t0)
