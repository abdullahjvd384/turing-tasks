import sys, time, json, numpy as np, gen, lik2, fit
from scipy.optimize import minimize
from scipy.special import expit, logit


def fitK(data, K, nd, th0=None, nchunk=2):
    build = lambda th: fit.matrices(fit.unpack(th, K, nd))
    f = lambda th: tuple(-x for x in lik2.value_and_grad(th, data, build, nchunk=nchunk))
    th0 = fit.init_theta(K, nd) if th0 is None else th0
    r = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=500))
    return r, fit.unpack(r.x, K, nd)


def ref(data, K=4):
    r12, _ = fitK(data, 1, 2)
    th0 = np.concatenate([r12.x[:5], [0] * (K - 1) + [np.log(0.05)], r12.x[5:]])
    return fitK(data, K, 2, th0)


# generic 3-state fully connected (H, L, D), no product structure
def g3_build(th):
    R = np.exp(th[:6]); eps = expit(th[6:9])
    Q = np.zeros((3, 3)); idx = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]
    for r, (i, j) in zip(R, idx):
        Q[i, j] = r
    np.fill_diagonal(Q, -Q.sum(1))
    emis = np.stack([1 - eps, eps])[:, :, None]
    return Q, np.zeros((1, 1)), emis


def g3(data):
    th0 = np.array([np.log(0.8), np.log(0.1), np.log(0.8), np.log(0.1), np.log(2.0), np.log(2.0),
                    logit(0.75), logit(0.3), logit(0.05)])
    f = lambda th: tuple(-x for x in lik2.value_and_grad(th, data, g3_build, nchunk=2))
    r = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=500))
    R = np.exp(r.x[:6])
    return r, dict(kHL=R[0], kLH=R[2])


def binned(mols, width=1.0):
    """1-ms bins, 2-state discrete HMM with binomial colour counts."""
    from scipy.stats import binom
    seqs = []
    for ticks, col, Tt in mols:
        nb_ = int(Tt * 0.001 / width)
        b = np.minimum((ticks * 0.001 / width).astype(int), nb_ - 1)
        nA = np.bincount(b, weights=col, minlength=nb_); n = np.bincount(b, minlength=nb_)
        seqs.append((nA.astype(int), n.astype(int)))
    def nll(th):
        p12, p21 = expit(th[0]), expit(th[1]); e = expit(th[2:4])
        P = np.array([[1 - p12, p12], [p21, 1 - p21]])
        pi = np.array([p21, p12]) / (p12 + p21)
        tot = 0.0
        for nA, n in seqs:
            em = np.stack([binom.pmf(nA, n, e[0]), binom.pmf(nA, n, e[1])], 1)
            a = pi * em[0]; s = a.sum(); tot += np.log(s); a /= s
            for t in range(1, len(n)):
                a = (a @ P) * em[t]; s = a.sum(); tot += np.log(s); a /= s
        return -tot
    r = minimize(nll, np.array([logit(0.5), logit(0.5), logit(0.75), logit(0.3)]), method="Nelder-Mead",
                 options=dict(maxiter=400, xatol=1e-4, fatol=1e-3))
    p12, p21 = expit(r.x[0]), expit(r.x[1])
    return r, dict(kHL=-np.log(1 - p12) / width, kLH=-np.log(1 - p21) / width)


SPECS = {
 "A": dict(kHL=0.8, kLH=0.8, epsH=0.75, epsL=0.3, epsD=0.05, bright=6.0,
           dark=dict(kind="mix", w=[0.85, 0.15], means=[0.2, 3.0]),
           z=dict(kind="markov", levels=[0.3, 1.7], gen=[[-0.07, 0.07], [0.07, -0.07]]),
           lam=(8, 14), n_mol=50, T_mean=500.0),
 "B": dict(kHL=1.2, kLH=0.6, epsH=0.8, epsL=0.25, epsD=0.04, bright=4.0,
           dark=dict(kind="lognorm", median=0.4, sigma=1.0, cap=30.0),
           z=dict(kind="redraw", atoms=list(np.random.default_rng(5).gamma(2.0, 0.5, 400)), dwell=15.0),
           lam=(8, 14), n_mol=50, T_mean=500.0),
 "C": dict(kHL=0.5, kLH=1.0, epsH=0.7, epsL=0.35, epsD=0.06, bright=8.0,
           dark=dict(kind="gamma", shape=3.0, mean=0.8),
           z=dict(kind="semi", vals=[0.4, 1.0, 2.2], probs=[0.4, 0.4, 0.2], shape=3.0, dwell=20.0),
           lam=(8, 14), n_mol=50, T_mean=500.0),
}


def norm_z(spec):
    z = spec["z"]
    if z["kind"] == "markov":
        pi = gen.stationary(np.array(z["gen"], float)); m = pi @ np.array(z["levels"])
        z["levels"] = list(np.array(z["levels"]) / m)
    elif z["kind"] == "redraw":
        a = np.clip(np.array(z["atoms"]), 0.2, 4.0); z["atoms"] = list(a / a.mean())
    elif z["kind"] == "semi":
        v = np.array(z["vals"]); z["vals"] = list(v / (np.array(z["probs"]) @ v))
    return spec


if __name__ == "__main__":
    name, seed = sys.argv[1], int(sys.argv[2])
    which = sys.argv[3].split(",")
    spec = dict(SPECS[name])
    if len(sys.argv) > 4:
        spec.update(eval(sys.argv[4]))
    spec = norm_z(spec)
    mols = gen.dataset(spec, seed)
    data = lik2.pack(mols)
    out = {}
    for w in which:
        t0 = time.time()
        if w.startswith("ref"):
            r, P = ref(data, int(w[3:]) if len(w) > 3 else 4)
        elif w == "g3":
            r, P = g3(data)
        elif w == "smooth":
            import smooth
            res = smooth.smoother(data, mols)
            for W, P in res.items():
                print(f"{name} s{seed} smooth{W:<3d} kHL {P['kHL']:.3f} ({np.log(P['kHL']/spec['kHL']):+.3f}) kLH {P['kLH']:.3f} ({np.log(P['kLH']/spec['kLH']):+.3f})", flush=True)
            continue
        elif w == "bin":
            r, P = binned(mols)
        else:
            K, nd = map(int, w.split("x"))
            r, P = fitK(data, K, nd)
        e = (np.log(P["kHL"] / spec["kHL"]), np.log(P["kLH"] / spec["kLH"]))
        print(f"{name} s{seed} {w:6s} {time.time()-t0:6.1f}s kHL {P['kHL']:.3f} ({e[0]:+.3f}) kLH {P['kLH']:.3f} ({e[1]:+.3f})", flush=True)
