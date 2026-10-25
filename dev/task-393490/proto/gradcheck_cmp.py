import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json, time
from cmp import Comparator
meta = json.load(open("data_A/meta.json"))
ys = [np.load(f"data_A/y_{i}.npy")[:, :800] for i in range(3)]
m = Comparator(nthreads=1); m.set_data(meta["forces"], ys)
rng = np.random.default_rng(1)
th = np.concatenate([0.5*rng.standard_normal(m.nG), np.log(0.5)+0.2*rng.standard_normal(m.nD), [np.log(0.5)]])
t0=time.time(); v, g = m.nll(th); print("eval", round(time.time()-t0,2), v)
worst = 0
for idx in list(range(0, m.n_par(), 4)) + [m.nG-1, m.n_par()-1]:
    e = np.zeros_like(th); e[idx] = 1e-5
    fd = (m.nll(th+e, grad=False) - m.nll(th-e, grad=False))/2e-5
    r = abs(g[idx]-fd)/max(1e-3, abs(fd)); worst = max(worst, r)
    if r > 1e-3: print(idx, g[idx], fd)
print("worst", worst)
