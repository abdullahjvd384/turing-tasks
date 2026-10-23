import time, numpy as np, gen, lik2, fit
p = dict(kHL=0.8, kLH=0.8, epsH=0.75, epsL=0.3, epsD=0.05, bright=6.0,
         dark=dict(kind="mix", w=[0.85, 0.15], means=[0.2, 3.0]),
         z=dict(kind="markov", levels=[0.3, 1.7], gen=[[-0.02, 0.02], [0.02, -0.02]]),
         lam=(8, 14), n_mol=8, T_mean=300.0)
mols = gen.dataset(p, 2)
data = lik2.pack(mols)
K, nd = 4, 2
build = lambda th: fit.matrices(fit.unpack(th, K, nd))
th = fit.init_theta(K, nd) + np.random.default_rng(0).normal(0, 0.1, 13)
ll, g = lik2.value_and_grad(th, data, build)
gfd = []
for j in range(len(th)):
    e = np.zeros_like(th); e[j] = 1e-5
    gfd.append((lik2.value(th + e, data, build) - lik2.value(th - e, data, build)) / 2e-5)
print(np.c_[g, gfd, g - np.array(gfd)])
