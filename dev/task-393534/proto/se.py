import sys, numpy as np, gen, lik2, fit, exper
name, seed = sys.argv[1], int(sys.argv[2])
spec = exper.norm_z(exper.SPECS[name])
if len(sys.argv) > 3:
    spec.update(eval(sys.argv[3]))
mols = gen.dataset(spec, seed); data = lik2.pack(mols)
print("photons", len(data[0]))
r, P = exper.ref(data)
K, nd = 4, 2
build = lambda th: fit.matrices(fit.unpack(th, K, nd))
g = lambda th: -lik2.value_and_grad(th, data, build, nchunk=2)[1]
x = r.x; n = len(x); H = np.zeros((n, n)); h = 1e-4
for j in range(n):
    e = np.zeros(n); e[j] = h
    H[:, j] = (g(x + e) - g(x - e)) / (2 * h)
H = (H + H.T) / 2
C = np.linalg.pinv(H)
def q(th):
    P = fit.unpack(th, K, nd); return np.array([np.log(P["kHL"]), np.log(P["kLH"])])
J = np.array([(q(x + np.eye(n)[j] * 1e-6) - q(x - np.eye(n)[j] * 1e-6)) / 2e-6 for j in range(n)]).T
se = np.sqrt(np.diag(J @ C @ J.T))
print(name, seed, "err", np.round(q(x) - np.log([spec["kHL"], spec["kLH"]]), 3), "se", np.round(se, 3))
