import time, numpy as np, gen, lik2, lik3, fit, exper
spec = exper.norm_z(exper.SPECS["A"])
mols = gen.dataset(spec, 3); data = lik2.pack(mols)
K, nd = 4, 2
build = lambda th: fit.matrices(fit.unpack(th, K, nd))
th = fit.init_theta(K, nd) + np.random.default_rng(1).normal(0, 0.1, 13)
for mod in (lik2, lik3):
    mod.value_and_grad(th, data, build, nchunk=2)
    t = time.time(); v, g = mod.value_and_grad(th, data, build, nchunk=2); t1 = time.time() - t
    t = time.time(); v2 = mod.value(th, data, build, nchunk=2); t2 = time.time() - t
    print(mod.__name__, len(data[0]), "vg %.3f s  v %.3f s" % (t1, t2), v, v2, g[:4])
