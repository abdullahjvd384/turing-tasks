"""usage: python3 oracle_posterior.py <dataset name, e.g. hidden_5>

Best achievable prediction of the realised fleet change: true c, sigma, beta, wear law and the TRUE law of R as
prior (fine grid; clipped atoms kept), posterior of each van's R given its 84-month record, posterior-expected
fleet rates. Its gap to the realised truth is irreducible (finite-sample) error, not estimator bias."""
import json, sys
import numpy as np
from scipy.special import logsumexp
from scipy import stats
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))
import generate_data as G
name = sys.argv[1]
spec = G.SPECS[name]
rng = np.random.default_rng(spec["seed"])
c, R, uniq, inv, F, x, d = G.simulate(spec, rng)
tr, base = G.truth(spec, c, R, uniq, inv, F)
# prior grid: true law of R (clip at 320 / 1450 as atoms)
kind = spec["R"][0]
if kind == "points":
    grid = np.array(spec["R"][1], float); prior = np.array(spec["R"][2], float)
else:
    edges = np.linspace(320, 1450, 341); grid = 0.5 * (edges[1:] + edges[:-1])
    if kind == "gamma":
        dist = stats.gamma(spec["R"][1], scale=spec["R"][2] / spec["R"][1])
    elif kind == "lognormal":
        dist = stats.lognorm(spec["R"][2], scale=spec["R"][1])
    elif kind == "uniform":
        dist = stats.uniform(spec["R"][1], spec["R"][2] - spec["R"][1])
    else:  # bimodal normal
        _, p1, m1, s1, m2, s2 = spec["R"]
        class Mix:
            def cdf(self, v): return p1 * stats.norm.cdf(v, m1, s1) + (1 - p1) * stats.norm.cdf(v, m2, s2)
        dist = Mix()
    prior = np.diff(dist.cdf(edges))
    grid = np.r_[320.0, grid, 1450.0]; prior = np.r_[dist.cdf(320.0), prior, 1 - dist.cdf(1450.0)]
keep = prior > 1e-12
grid, prior = grid[keep], prior[keep] / prior[keep].sum()
P, p0 = G.programme_ccps(c, grid, spec["sigma"], spec["beta"], F, spec["programme"], spec["months"])
pi0 = G.stationary_dist(p0, F)
N, T = x.shape
LL = np.log(pi0[:, x[:, 0]]).T
for t in range(T):
    pr = np.clip(P[t][:, x[:, t]], 1e-300, 1 - 1e-16)
    LL += np.where(d[:, t][None, :] == 1, np.log(pr), np.log1p(-pr)).T
Lt = LL + np.log(prior)[None, :]
q = np.exp(Lt - logsumexp(Lt, axis=1, keepdims=True))
def fleet(b):
    V, p = G.solve(c, grid, spec["sigma"], spec["beta"], F, b)
    return (q @ (G.stationary_dist(p, F) * p).sum(1)).mean()
b0 = fleet(np.zeros(G.X))
est = [fleet(G.bonus_vec(s["bonus_eur"], s["max_tread_mm"])) / b0 - 1 for s in spec["schemes"]]
print(json.dumps({"dataset": name, "truth": tr, "true_parameter_posterior_estimate": dict(change_1=est[0], change_2=est[1]),
                  "irreducible_error": dict(change_1=est[0] - tr["change_1"], change_2=est[1] - tr["change_2"]),
                  "posterior_sd_of_R_mean": float(np.sqrt((q * (grid[None] - (q @ grid)[:, None]) ** 2).sum(1)).mean())}))
