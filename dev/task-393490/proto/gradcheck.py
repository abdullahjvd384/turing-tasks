import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json, time
from hmm import Model
meta = json.load(open("data_A/meta.json"))
ys = [np.load(f"data_A/y_{i}.npy")[:, :1500] for i in range(3)]
m = Model()
m.set_data(meta["forces"], ys)
rng = np.random.default_rng(0)
th = np.concatenate([0.3*rng.standard_normal(m.nG-1), np.log(0.5)+0.2*rng.standard_normal(m.nD), [np.log(0.5)]])
t0=time.time(); v, g = m.nll(th); print("eval", time.time()-t0, v)
t0=time.time(); v, g = m.nll(th); print("eval2", time.time()-t0)
for idx in [0, 5, 12, 23, 24, 28, 32, m.n_par()-1]:
    e = np.zeros_like(th); e[idx] = 1e-5
    fd = (m.nll(th+e, grad=False) - m.nll(th-e, grad=False))/2e-5
    print(idx, g[idx], fd, abs(g[idx]-fd)/max(1e-8, abs(fd)))
