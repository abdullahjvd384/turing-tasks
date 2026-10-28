import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, "..")
from sim import simulate
tr = json.loads(Path("../bench/truth.json").read_text())["b11"]
A = np.array(tr["A"]); mu = np.array(tr["mu"]); T = 1460.0; K = 3; SC = 2.0
def em(td, cd, iters, report):
    n = len(td); m = np.full(K, n / (K * T)); Ah = np.full((K, K), 0.15)
    lo = np.searchsorted(td, td - 40.0)
    C = np.concatenate([np.full(c - lo[c], c) for c in range(n)]); P = np.concatenate([np.arange(lo[c], c) for c in range(n)])
    x = (td[C] - td[P]) / SC; gv = x * x * np.exp(-x) / (2 * SC)
    y = (T - td) / SC; comp = 1 - np.exp(-y) * (1 + y + 0.5 * y * y)
    out = {}
    for it in range(1, iters + 1):
        lp = Ah[cd[C], cd[P]] * gv; tot = m[cd].copy(); np.add.at(tot, C, lp)
        w = lp / tot[C]; wb = m[cd] / tot
        m = np.array([wb[cd == i].sum() / T for i in range(K)])
        num = np.zeros((K, K)); np.add.at(num, (cd[C], cd[P]), w)
        Ah = num / np.array([comp[cd == j].sum() for j in range(K)])[None]
        if it in report: out[it] = max(abs(np.linalg.eigvals(Ah)))
    return out
for seed in (5, 6, 7, 8):
    td, cd, n = simulate(seed, A, mu, 1.0, 0.0, T, 3.0, 6.0, "const")
    r = em(td.astype(float), cd.astype(np.int64), 3000, {100, 300, 1000, 3000})
    print(seed, n, {k: round(v, 3) for k, v in r.items()}, flush=True)
