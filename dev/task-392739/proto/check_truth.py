import numpy as np, time
from core import *
rng = np.random.default_rng(1)
alpha = np.array([0.85, 0.15]); Q = np.array([[-0.06, 0.06], [0.03, -0.03]]); h = np.array([0.08, 0.008])
d = np.array([0.01, 0.04]); mu = np.array([2.0, 0.0]); sigma = 0.7; W = 24.0; delta = 3.0
print("pi", stationary(Q), "beta", entry_law(alpha, Q, h))
t0 = time.time()
print("entry law by stream MC", simulate_cohort_from_stream(rng, 4000, alpha, Q, h, d, mu, sigma, W, delta, 600.0), time.time() - t0)
q = quantiles_inc([0.1, 0.5, 0.9], alpha, Q, h)
print("incident quantiles exact", q)
# MC of incident law
T = []
for i in range(20000):
    s0 = rng.choice(2, p=alpha)
    segs, te, m = sim_path(rng, s0, Q, h[:, None], 1e9)
    T.append(te)
print("MC", np.quantile(T, [0.1, 0.5, 0.9]))
# prevalent law quantiles (what the cohort shows)
beta = entry_law(alpha, Q, h)
print("prevalent-start quantiles", quantiles_inc([0.1, 0.5, 0.9], beta, Q, h), "stationary-start", quantiles_inc([0.1,0.5,0.9], stationary(Q), Q, h))
