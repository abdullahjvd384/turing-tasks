"""Selection-corrected mean effect: NPMLE grid prior for G jointly with a
step-function publication probability p(t) (Hedges-type), conditional on s."""
import argparse, json
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
from scipy.special import logsumexp, expit

CUTS = np.array([-2.58, -1.96, -1.645, -1.0, 0.0, 1.0, 1.645, 1.96, 2.58, 3.5])


def fit(y, s, ngrid=81, cuts=CUTS):
    lo, hi = np.percentile(y, 0.5) - 0.5, np.percentile(y, 99.5) + 0.5
    th = np.linspace(lo, hi, ngrid)
    t = y / s
    bins = np.searchsorted(cuts, t)
    J = len(cuts) + 1
    cnt = np.bincount(bins, minlength=J).astype(float)
    logf = norm.logpdf((y[:, None] - th[None, :]) / s[:, None]) - np.log(s)[:, None]
    edges = np.concatenate([[-np.inf], cuts, [np.inf]])
    cdf = norm.cdf(edges[None, None, :] - th[None, :, None] / s[:, None, None])
    M = np.diff(cdf, axis=2)  # n,k,J
    n = len(y)

    def f(x):
        a, b = x[:ngrid], x[ngrid:]
        lw = a - logsumexp(a)
        w = np.exp(lw)
        sg = expit(b)
        p = 0.1 + 0.9 * sg
        L = logf + lw[None, :]
        ls = logsumexp(L, axis=1)
        post = np.exp(L - ls[:, None])
        Mp = M @ p  # n,k
        Z = Mp @ w
        val = ls.sum() + (np.log(p) * cnt).sum() - np.log(Z).sum()
        g_lw = post.sum(0) - w * (Mp / Z[:, None]).sum(0)
        g_a = g_lw - w * g_lw.sum()
        Mw = np.einsum("nkj,k->nj", M, w)
        g_lp = cnt - p * (Mw / Z[:, None]).sum(0)
        g_b = g_lp / p * 0.9 * sg * (1 - sg)
        return -val / n, -np.concatenate([g_a, g_b]) / n

    x0 = np.zeros(ngrid + J)
    r = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "maxfun": 10000})
    a = r.x[:ngrid]
    w = np.exp(a - logsumexp(a))
    p = 0.1 + 0.9 * expit(r.x[ngrid:])
    return float(w @ th), r, p / p.max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    d = pd.read_csv(f"{a.data_dir}/studies.csv")
    y = d["estimate"].to_numpy(float)
    s = d["std_error"].to_numpy(float)
    m, r, p = fit(y, s)
    with open(a.output, "w") as f:
        json.dump({"mean_effect": m}, f)


if __name__ == "__main__":
    main()
