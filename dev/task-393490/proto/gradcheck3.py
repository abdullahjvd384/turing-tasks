import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json
import hmm2
meta = json.load(open("data_A/meta.json"))
ys = [np.load(f"data_A/y_{i}.npy")[:, :800] for i in range(3)]
m = hmm2.Model(blur=False, trap=True, nthreads=1); m.set_data(meta["forces"], ys)
rng = np.random.default_rng(0)
th = np.concatenate([0.3*rng.standard_normal(m.nG-1), np.log(0.5)+0.2*rng.standard_normal(m.nD), [np.log(0.5)]])
v, g = m.nll(th); worst = 0
for idx in list(range(0, m.n_par(), 3)) + [m.n_par()-1]:
    e = np.zeros_like(th); e[idx] = 1e-5
    fd = (m.nll(th+e, grad=False) - m.nll(th-e, grad=False))/2e-5
    worst = max(worst, abs(g[idx]-fd)/max(1e-3, abs(fd)))
print("trap worst", worst)
