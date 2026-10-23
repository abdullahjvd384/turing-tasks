import time, numpy as np, gen, lik2, fit
from scipy.optimize import minimize
p = dict(kHL=0.8, kLH=0.8, epsH=0.75, epsL=0.3, epsD=0.05, bright=6.0,
         dark=dict(kind="mix", w=[0.85, 0.15], means=[0.2, 3.0]),
         z=dict(kind="markov", levels=[0.3, 1.7], gen=[[-0.02, 0.02], [0.02, -0.02]]),
         lam=(8, 14), n_mol=50, T_mean=500.0)
mols = gen.dataset(p, 1)
data = lik2.pack(mols)
def run(K, nd, th0):
    build = lambda th: fit.matrices(fit.unpack(th, K, nd))
    f = lambda th: tuple(-x for x in lik2.value_and_grad(th, data, build, nchunk=2))
    t0 = time.time()
    r = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=500))
    P = fit.unpack(r.x, K, nd)
    print(K, nd, round(time.time()-t0,1), r.nfev, round(r.fun,2), "kHL %.3f kLH %.3f" % (P["kHL"], P["kLH"]), r.message)
    return r
t = time.time(); lik2.value_and_grad(fit.init_theta(4,2), data, lambda th: fit.matrices(fit.unpack(th,4,2)), nchunk=2); print("vg", time.time()-t)
t = time.time(); lik2.value_and_grad(fit.init_theta(4,2), data, lambda th: fit.matrices(fit.unpack(th,4,2)), nchunk=2); print("vg", time.time()-t)
r12 = run(1, 2, fit.init_theta(1, 2))
th0 = np.concatenate([r12.x[:5], [0,0,0, np.log(0.03)], r12.x[5:]])
run(4, 2, th0)
