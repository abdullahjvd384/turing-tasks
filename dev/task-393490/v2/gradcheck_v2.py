import os, sys; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np, time
sys.path.insert(0, "../../../tasks/task-393490/solution")
import estimate as R
grouped, setup, query = R.load(sys.argv[1])
grouped = [(F, Y[:, :600]) for F, Y in grouped]
for mode in ("exact", "instant"):
    m = R.Model(grouped, setup["kT_pN_nm"], 1.0, M=24, mode=mode)
    rng = np.random.default_rng(0)
    th = R.initial_theta(m, grouped, setup["kT_pN_nm"], setup["noise_sd_nm"])
    th[: m.nG - 1] += 0.2 * rng.standard_normal(m.nG - 1); th[m.nG - 1: m.nG - 1 + m.nD] += 0.2 * rng.standard_normal(m.nD)
    th[-4] = np.log(5.0); th[-3] = np.log(1/200); th[-2] = np.log(1/350)
    t0 = time.time(); v, g = m.nll(th); print(mode, "eval", round(time.time() - t0, 2), v)
    worst = 0
    for idx in list(range(0, m.n_par(), 4)) + list(range(m.n_par() - 4, m.n_par())):
        e = np.zeros_like(th); e[idx] = 1e-5
        fd = (m.nll(th + e)[0] - m.nll(th - e)[0]) / 2e-5
        r = abs(g[idx] - fd) / max(1e-3, abs(fd)); worst = max(worst, r)
        if r > 1e-4: print("  ", idx, g[idx], fd)
    print(mode, "worst rel err", worst)
