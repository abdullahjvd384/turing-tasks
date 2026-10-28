"""Simulator: K-type epidemic branching (Hawkes) with importations mu_i * L(t) (hidden persistent level) and
genealogy-dependent detection: an infection whose parent was detected is detected with probability
pt = pi1 + (1 - pi1) * pi0 (traced, else symptoms); every other infection (incl. importations) with pi0.
Returns detected infection times and types (exact times) and the truth."""
import numpy as np
def level_path(rng, T, form):
    """Piecewise-constant persistent level with E[L] = 1 (forms: 'switch' Markov regimes, 'ou' log-OU on 1-day steps)."""
    if form == "const":
        return [(0.0, T, 1.0)]
    if form == "switch":
        t, seg = 0.0, []
        while t < T:
            d = rng.exponential(30.0); seg.append((t, min(t + d, T), rng.lognormal(-0.18, 0.6))); t += d
        return seg
    if form == "ou":
        n = int(np.ceil(T)); x = np.zeros(n); phi = np.exp(-1 / 25.0)
        for k in range(1, n): x[k] = phi * x[k - 1] + np.sqrt(1 - phi ** 2) * 0.6 * rng.normal()
        return [(k, min(k + 1.0, T), np.exp(x[k] - 0.18)) for k in range(n)]
def simulate(seed, A, mu, pi0, pi1, T, gshape, gmean, form="switch"):
    rng = np.random.default_rng(seed); K = len(mu); gscale = gmean / gshape
    tim, typ, det = [], [], []
    for a, b, lev in level_path(rng, T, form):
        for i in range(K):
            n = rng.poisson(mu[i] * lev * (b - a))
            tim += list(rng.uniform(a, b, n)); typ += [i] * n
    det = list(rng.random(len(tim)) < pi0)
    frontier = list(range(len(tim))); pt = pi1 + (1 - pi1) * pi0
    while frontier:
        new = []
        for p in frontier:
            for i in range(K):
                m = rng.poisson(A[i][typ[p]])
                if m:
                    tc = tim[p] + rng.gamma(gshape, gscale, m)
                    for x in tc[tc < T]:
                        tim.append(x); typ.append(i); det.append(rng.random() < (pt if det[p] else pi0)); new.append(len(tim) - 1)
        frontier = new
    tim = np.array(tim); typ = np.array(typ); det = np.array(det)
    o = np.argsort(tim)
    return tim[o][det[o]], typ[o][det[o]], len(tim)
