import sys, numpy as np
sys.path.insert(0, "../../tasks/task-382828/solution")
import estimate as E
rng = np.random.default_rng(2)
x = np.exp(rng.normal(0, 0.5, 2000)) * (np.expm1(-0.1 * np.log(rng.random(2000))) / 0.1)
c = E.CoupledFast()
m = E.Model(x, [c, E.Binary()])
th = np.concatenate([[0.12, 0.3], c.init((5, 20), (20, 6), [-0.5], [0.3, 0.6, 0.9]) + rng.normal(0, 0.2, c.size), E.Binary().init(300)])
T, p0 = c.trans(c.split(th[2:2 + c.size])[0])
print("rows ok", np.allclose(T.sum(1), 1), "p0", round(p0.sum(), 6))
f, g = m.nll(th)
num = np.array([(m.nll(th + e)[0] - m.nll(th - e)[0]) / 2e-5 for e in np.eye(th.size) * 1e-5])
print("grad check max abs diff", np.abs(g - num).max(), "max|g|", np.abs(g).max())
