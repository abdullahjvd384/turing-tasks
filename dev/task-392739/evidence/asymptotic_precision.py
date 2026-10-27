"""Asymptotic precision of the scored quantiles on every shipped dataset (solution/evidence/asymptotic_precision.txt):
the observed information of the full likelihood (marker series + exits + Poisson cohort size) at the generating
parameters on the shipped cohort, inverted, carried to the log quantiles by the delta method; plus the length-bias
amplification of the onset law and the relative contrast of the two wrong start laws (entry law, stationary law)."""
import json
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.linalg import solve

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-392739"))
sys.path.insert(0, os.path.join(TASK, "tests"))
sys.path.insert(0, os.path.join(TASK, "solution"))
import generate_data as G  # noqa: E402
import estimate as R       # noqa: E402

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


lines = ["Asymptotic relative standard deviation of each scored quantile at the generating parameters, from the observed",
         "information of the full likelihood (marker series, exits, Poisson cohort size) on the shipped cohort (delta method on",
         "the log quantiles); 'amplification' = largest ratio (sum of absolute terms / net) in the inversion alpha ∝ beta (Lambda - Q);",
         "'entry' / 'stationary' = relative error of the quantiles when the incident law is started from the entry law beta or from",
         "the stationary law pi instead of the onset law alpha (the two natural wrong start laws).",
         "dataset    K  rel SD t10/t50/t90        amplification  entry-law start error t10/t50/t90   stationary start error t10/t50/t90"]
for name, seed, alpha, Q, h, d, mu, sigma, W, delta, n in G.SPECS:
    alpha, Q, h, d, mu = map(lambda a: np.array(a, float), (alpha, Q, h, d, mu))
    K = len(h)
    hid = name.startswith("hidden")
    ddir = os.path.join(TASK, "tests" if hid else "environment", "data", name)
    import shutil, tempfile
    tmp = tempfile.mkdtemp()
    for f in ("followup.csv", "marker.csv", "design.json"):
        shutil.copyfile(os.path.join(ddir, ("hidden_" if hid else "") + f), os.path.join(tmp, f))
    D, levels = R.load(tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    lik = R.Likelihood(D, K)
    th = R.pack(alpha, Q, h, d, mu, sigma)
    H = hessian(lik.negloglik, th)
    cov = np.linalg.inv(H)
    g = grad(lambda x: np.log(R.quantiles_inc(LEV, *R.unpack(x, K)[:3])), th)
    sd = np.sqrt(np.einsum("ik,ij,jk->k", g, cov, g))
    q = G.quantiles_inc(LEV, alpha, Q, h)
    beta = G.entry_law(alpha, Q, h); pi = G.stationary(Q)
    qb = G.quantiles_inc(LEV, beta, Q, h); qp = G.quantiles_inc(LEV, pi, Q, h)
    M = np.diag(h) - Q
    terms = beta[:, None] * M
    amp = float(np.max(np.abs(terms).sum(axis=0) / np.abs(terms.sum(axis=0))))
    lines.append(f"{name:9s}  {K}  {sd[0]:.4f} / {sd[1]:.4f} / {sd[2]:.4f}   {amp:5.2f}          "
                 f"{qb[0]/q[0]-1:+.3f} / {qb[1]/q[1]-1:+.3f} / {qb[2]/q[2]-1:+.3f}               "
                 f"{qp[0]/q[0]-1:+.3f} / {qp[1]/q[1]-1:+.3f} / {qp[2]/q[2]-1:+.3f}")
    print(lines[-1], flush=True)
out = os.path.join(TASK, "solution", "evidence", "asymptotic_precision.txt")
open(out, "w", newline="\n").write("\n".join(lines) + "\n")
print("written", out)
