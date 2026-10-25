import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json, cProfile, pstats
from hmm import Model
meta = json.load(open("data_A/meta.json"))
ys = [np.load(f"data_A/y_{i}.npy") for i in range(3)]
m = Model(); m.set_data(meta["forces"], ys)
th = np.concatenate([np.zeros(m.nG-1), np.log(0.5)*np.ones(m.nD), [np.log(0.5)]])
m.nll(th)
cProfile.run("m.nll(th)", "p.out")
pstats.Stats("p.out").sort_stats("tottime").print_stats(8)
