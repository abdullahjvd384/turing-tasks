import time, numpy as np, gen, lik, fit
p = dict(kHL=0.8, kLH=0.8, epsH=0.75, epsL=0.3, epsD=0.05, bright=6.0,
         dark=dict(kind="mix", w=[0.85, 0.15], means=[0.2, 3.0]),
         z=dict(kind="markov", levels=[0.3, 1.7], gen=[[-0.02, 0.02], [0.02, -0.02]]),
         lam=(8, 14), n_mol=50, T_mean=500.0)
t0=time.time(); mols = gen.dataset(p, 1); print("gen", time.time()-t0, sum(len(m[0]) for m in mols))
data = lik.pack(mols)
th = fit.init_theta(4, 2); fit.nll(th, data, 4, 2)
t0=time.time(); v = fit.nll(th, data, 4, 2); print("eval", time.time()-t0, v)
for K, nd in [(1, 0), (1, 2), (4, 0), (4, 2)]:
    t0=time.time(); r, P = fit.fit(data, K, nd)
    print(K, nd, round(time.time()-t0,1), r.nfev, round(r.fun,2), "kHL %.3f kLH %.3f" % (P["kHL"], P["kLH"]), "eps", np.round([P["eH"],P["eL"],P["eD"]],3), "z", np.round(P["z"],2), np.round(P["w"],2), "rho %.4f" % P["rho"], "kb %.3f"%P["kb"], np.round(P["rj"],3), np.round(P["pj"],2))
