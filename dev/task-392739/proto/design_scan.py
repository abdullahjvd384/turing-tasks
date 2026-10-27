"""Design scan for task 392739: for a candidate specification compute (a) the length-bias amplification of the onset
law, (b) the relative contrast of the shortcut start laws (entry law beta, stationary law pi) against the incident
quantiles, (c) the asymptotic relative SD of each scored quantile (delta method on the observed information of the
full likelihood at the generating parameters, one simulated cohort of the stated size), (d) the fraction of exits.
usage: python design_scan.py  (edits CANDIDATES below)"""
import os, sys, json, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import stationary, entry_law, quantiles_inc, simulate_cohort
from fit import Data, negloglik, unpack

LEV = [0.1, 0.5, 0.9]


def theta_of(alpha, Q, h, d, mu, sigma):
    K = len(h)
    return np.concatenate([np.log(alpha[1:] / alpha[0]), np.log([Q[i, j] for i in range(K) for j in range(K) if i != j]),
                           np.log(h), np.log(d), mu, [np.log(sigma)]])


def hessian(f, x, eps=1e-4):
    n = len(x)
    H = np.zeros((n, n))
    f0 = f(x)
    for i in range(n):
        ei = np.zeros(n); ei[i] = eps
        for j in range(i, n):
            ej = np.zeros(n); ej[j] = eps
            if i == j:
                H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / eps ** 2
            else:
                H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * eps ** 2)
    return H


def grad(fq, x, eps=1e-5):
    g = np.zeros((len(x), 3))
    for i in range(len(x)):
        e = np.zeros(len(x)); e[i] = eps
        g[i] = (fq(x + e) - fq(x - e)) / (2 * eps)
    return g


def analyse(name, alpha, Q, h, d, mu, sigma, W, delta, n, seed=1):
    alpha, Q, h, d, mu = map(lambda a: np.array(a, float), (alpha, Q, h, d, mu))
    K = len(h)
    q = quantiles_inc(LEV, alpha, Q, h)
    beta = entry_law(alpha, Q, h); pi = stationary(Q)
    qb = quantiles_inc(LEV, beta, Q, h); qp = quantiles_inc(LEV, pi, Q, h)
    M = np.diag(h) - Q
    terms = beta[:, None] * M                       # alpha_k ∝ sum_j beta_j M_jk
    amp = float(np.max(np.abs(terms).sum(axis=0) / np.abs(terms.sum(axis=0))))
    rng = np.random.default_rng(seed)
    recs = simulate_cohort(rng, n, alpha, Q, h, d, mu, sigma, W, delta)
    kinds = np.array([r[2] for r in recs])
    tau = [r[1] for r in recs]; kind = [{"event": 0, "dropout": 1, "censored": 2}[k] for k in kinds]
    ids = np.concatenate([[i] * len(r[3]) for i, r in enumerate(recs)]); vj = np.concatenate([np.arange(len(r[3])) for r in recs])
    yv = np.concatenate([r[4] for r in recs])
    D = Data(tau, kind, (ids, vj, yv), W, delta)
    th = theta_of(alpha, Q, h, d, mu, sigma)
    t0 = time.time()
    H = hessian(lambda x: negloglik(x, D, K), th)
    cov = np.linalg.inv(H)
    g = grad(lambda x: np.log(quantiles_inc(LEV, *unpack(x, K, "reference")[:3])), th)
    sd = np.sqrt(np.einsum("ik,ij,jk->k", g, cov, g))
    out = {"name": name, "K": K, "q": q.round(3).tolist(), "W": W,
           "contrast_entry": (qb / q - 1).round(3).tolist(), "contrast_stationary": (qp / q - 1).round(3).tolist(),
           "amplification": round(amp, 2), "asym_rel_sd": sd.round(4).tolist(),
           "exits": {k: int((kinds == k).sum()) for k in ("event", "dropout", "censored")}, "beta": beta.round(3).tolist(),
           "pi": pi.round(3).tolist(), "sec": round(time.time() - t0)}
    print(json.dumps(out), flush=True)
    return out


CANDIDATES = [
    # name, alpha, Q, h, d, mu, sigma, W, delta, n
    ("cur_h1", [0.85, 0.15], [[-0.05, 0.05], [0.025, -0.025]], [0.12, 0.010], [0.008, 0.030], [1.5, 0.0], 0.6, 24.0, 3.0, 4500),
    ("A2a", [0.80, 0.20], [[-0.02, 0.02], [0.02, -0.02]], [0.20, 0.010], [0.010, 0.030], [1.5, 0.0], 0.6, 24.0, 3.0, 6000),
    ("A2b", [0.70, 0.30], [[-0.03, 0.03], [0.015, -0.015]], [0.15, 0.008], [0.010, 0.040], [0.0, 1.5], 0.6, 30.0, 3.0, 6000),
    ("A2c", [0.90, 0.10], [[-0.04, 0.04], [0.01, -0.01]], [0.25, 0.012], [0.020, 0.050], [0.0, 1.5], 0.5, 36.0, 4.0, 6000),
    ("A2d", [0.60, 0.40], [[-0.015, 0.015], [0.03, -0.03]], [0.10, 0.005], [0.03, 0.01], [-1.0, 1.0], 0.8, 24.0, 2.0, 6000),
    ("A3a", [0.60, 0.30, 0.10], [[-0.04, 0.03, 0.01], [0.02, -0.05, 0.03], [0.01, 0.03, -0.04]],
     [0.20, 0.04, 0.005], [0.004, 0.015, 0.045], [2.5, 1.0, -0.5], 0.5, 30.0, 3.0, 7000),
    ("A3b", [0.50, 0.40, 0.10], [[-0.05, 0.04, 0.01], [0.015, -0.035, 0.02], [0.01, 0.02, -0.03]],
     [0.15, 0.03, 0.004], [0.010, 0.030, 0.060], [1.0, 2.5, 4.0], 0.7, 24.0, 2.0, 7000),
    ("A3c", [0.45, 0.35, 0.20], [[-0.03, 0.02, 0.01], [0.02, -0.04, 0.02], [0.01, 0.02, -0.03]],
     [0.12, 0.03, 0.004], [0.006, 0.012, 0.035], [3.5, 2.0, 0.5], 0.8, 30.0, 3.0, 7000),
]

if __name__ == "__main__":
    names = sys.argv[1:]
    for c in CANDIDATES:
        if not names or c[0] in names:
            analyse(*c)
