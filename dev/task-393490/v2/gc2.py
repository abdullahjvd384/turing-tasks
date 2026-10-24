import numpy as np, time
import estimate2 as E, fam2, sim2
p = fam2.A
segs = list(np.load("A_segs.npy")) if __import__("os").path.exists("A_segs.npy") else None
if segs is None:
    raise SystemExit("no data yet")
segs = [y[:1500] for y in segs]
conds = [(f, p["dt"]) for f in p["forces"]]
allY = np.concatenate(segs); lo, hi = np.quantile(allY, 0.0005) - 1, np.quantile(allY, 0.9995) + 1
m = E.Model(segs, conds, lo, hi, p["xl"], p["xr"])
th = E.symmetry_breaking(m, E.initial(m, segs, conds), 1.0)
th = th + 0.03 * np.random.default_rng(1).standard_normal(len(th))
print("n states", m.n, "params", len(th), m.sizes)
t = time.time(); v, g = m.value_grad(th); print("first", time.time() - t)
t = time.time(); v, g = m.value_grad(th); print("second", time.time() - t)
nG, nf = m.nG, len(m.free)
for j in [3, nG + 2, nG + nf + 3, nG + 2 * nf + 4, len(th) - 1]:
    e = np.zeros(len(th)); e[j] = 1e-5
    print(j, g[j], (m.value_grad(th + e)[0] - m.value_grad(th - e)[0]) / 2e-5, flush=True)
print("mfpt", m.mfpt(th, 12.6, 0.0, 18.0))
