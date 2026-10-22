import os, sys, numpy as np
os.environ["NUMBA_NUM_THREADS"] = "2"
sys.path.insert(0, "."); sys.path.insert(0, "../../../tasks/task-393492/solution")
import gen2, estimate as E
spec = dict(gen2.G.SPECS["hidden_2"]); spec["n"] = 150; spec["frailty"] = ((0.5, 3.0), (0.8, 0.2))
gen2.write(spec, "data/gc")
v, pt = E.load("data/gc"); data = E.build(v, pt, E.knots_from(v))
rng = np.random.default_rng(1)
for kw in [dict(het="npmle"), dict(het="gamma"), dict(het="atoms2"), dict(het="homog"),
           dict(het="npmle", visits=False), dict(het="npmle", on23=False), dict(het="atoms2", misclass=False),
           dict(het="npmle", g="const")]:
    m = E.Model(data, **kw)
    th = m.start(v, pt) + 0.05 * rng.standard_normal(len(m.names))
    f0, g0 = m.f(th)
    h = 1e-5
    num = np.array([(m.f(th + h * np.eye(len(th))[i])[0] - m.f(th - h * np.eye(len(th))[i])[0]) / (2 * h) for i in range(len(th))])
    rel = np.max(np.abs(num - g0) / (np.abs(num) + 1.0))
    worst = m.names[int(np.argmax(np.abs(num - g0) / (np.abs(num) + 1.0)))]
    print(kw, "nll", round(f0, 3), "max rel err", f"{rel:.2e}", worst, flush=True)
