import os, sys, numpy as np
os.environ["NUMBA_NUM_THREADS"] = "2"
sys.path.insert(0, "."); sys.path.insert(0, "../../../tasks/task-393492/solution")
import gen2, estimate as E
spec = dict(gen2.G.SPECS["hidden_2"]); spec["n"] = 120; spec["frailty"] = ((0.55, 3.05), (0.82, 0.18)); spec["trigger"] = (0.6, 1.0, 8.0)
gen2.write(spec, "data/gc2")
v, pt = E.load("data/gc2"); data = E.build(v, pt, E.knots_from(v))
rng = np.random.default_rng(2)
for kw in [dict(het="npmle", trig=True), dict(het="npmle", trig=False), dict(het="gamma", trig=True), dict(het="atoms2", trig=True),
           dict(het="homog", trig=True), dict(het="npmle", trig=True, misclass=False), dict(het="npmle", trig=True, g="const"),
           dict(het="npmle", visits=False)]:
    m = E.Model(data, **kw)
    th = m.start(v, pt) + 0.05 * rng.standard_normal(len(m.names))
    f0, g0 = m.f(th)
    h = 1e-5
    num = np.array([(m.f(th + h * np.eye(len(th))[i])[0] - m.f(th - h * np.eye(len(th))[i])[0]) / (2 * h) for i in range(len(th))])
    rel = np.abs(num - g0) / (np.abs(num) + 1.0)
    print(kw, "nll", round(f0, 3), "max rel err", f"{rel.max():.2e}", m.names[int(np.argmax(rel))], flush=True)
