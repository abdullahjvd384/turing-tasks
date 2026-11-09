"""Complete-information check: NPMLE of the salience law from the TRUE answer counts (true parents, true q, M)."""
import json, sys
import numpy as np
from gen2 import BENCH, listeners
GRID = np.linspace(0, 3.2, 65)
for s in sys.argv[1:]:
    tr = json.load(open(f"bench/{s}/truth.json")); L = np.load(f"bench/{s}/latent.npz")
    import pandas as pd
    sp = pd.read_csv(f"bench/{s}/calls.csv")["species"].to_numpy()
    par, cause = L["par"], L["cause"]
    n = len(sp); cnt = np.zeros((n, 3), int)
    np.add.at(cnt, (par[cause == 2], sp[cause == 2]), 1)
    A = np.asarray(tr["A"]); M = listeners(tr["L"]); q = np.where(M > 0, A / np.maximum(M, 1), 0)
    ll = np.zeros((n, len(GRID)))
    for i in range(3):
        Mi = M[i, sp]; qi = q[i, sp]
        p = np.minimum(GRID[None, :] * qi[:, None], 0.999)
        with np.errstate(divide="ignore"):
            ll += np.where(cnt[:, i:i+1] > 0, cnt[:, i:i+1] * np.log(np.maximum(p, 1e-300)), 0) + (Mi - cnt[:, i])[:, None] * np.log(1 - p)
    ll[:, 0] = np.where(cnt.sum(1) > 0, -np.inf, ll[:, 0])
    pi = np.ones(len(GRID)) / len(GRID)
    for it in range(3000):
        w = ll + np.log(np.maximum(pi, 1e-300)); w -= w.max(1, keepdims=True); w = np.exp(w); w /= w.sum(1, keepdims=True)
        pi = w.mean(0)
    mu = pi @ GRID; V = pi @ GRID**2 / mu**2 - 1
    # moment estimator from cross-species sibling pairs
    print(s, "true V", round(tr["V"], 3), "complete-info NPMLE V", round(V, 3), "mean", round(mu, 3), "real nu var", round(L["nu"].var(), 3))
