import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, "../../../tasks/task-393490/solution/evidence")
import comparator as C

grouped, setup, query = C.load(sys.argv[1], False)
grouped = [(F, Y[:, :600]) for F, Y in grouped]
m = C.Comparator(setup["kT_pN_nm"], M=32, y0=-3.0)
m.set_data([g[0] for g in grouped], [g[1] for g in grouped])
rng = np.random.default_rng(1)
th = C.initial(m, grouped, setup["kT_pN_nm"], setup["noise_sd_nm"])
th[: m.nG] += 0.1 * rng.standard_normal(m.nG)
th[-4] = np.log(5.0)
th[-3] = np.log(1 / 200)
th[-2] = np.log(1 / 350)
t0 = time.time()
v, g = m.nll(th)
print("eval", round(time.time() - t0, 2), v)
worst = 0
for idx in list(range(0, m.n_par(), 4)) + list(range(m.n_par() - 4, m.n_par())):
    e = np.zeros_like(th)
    e[idx] = 1e-5
    fd = (m.nll(th + e, grad=False) - m.nll(th - e, grad=False)) / 2e-5
    r = abs(g[idx] - fd) / max(1e-3, abs(fd))
    worst = max(worst, r)
    if r > 1e-4:
        print("  ", idx, g[idx], fd)
print("comparator worst rel err", worst)
print("chain mfpt", [np.log10(C.chain_mfpt(m, th, F, query["q_start_nm"], query["q_end_nm"])) for F in query["forces_pN"]])
