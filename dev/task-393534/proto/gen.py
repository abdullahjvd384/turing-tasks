"""Prototype generator: smFRET photon streams with conformational switching (2 states, k_LH modulated by a
slow hidden factor Z(t) of mean 1), acceptor blinking (exponential bright periods, dark periods of a hidden law),
Poisson photons of constant total rate per molecule, colour = acceptor with probability eps(state).
Units: ms; timestamps in integer microseconds."""
import numpy as np

TICK = 0.001  # ms per tick (1 us)


def z_process(form, rng, T, burn=1000.0):
    """Piecewise-constant Z path on [-burn, T]: returns change times (ascending, first = -burn) and levels."""
    kind = form["kind"]
    t = -burn
    times, levels = [], []
    if kind in ("markov",):              # finite-state Markov chain: levels, generator rows
        lv = np.asarray(form["levels"], float)
        G = np.asarray(form["gen"], float)
        pi = stationary(G)
        s = rng.choice(len(lv), p=pi)
        while t < T:
            times.append(t); levels.append(lv[s])
            out = -G[s, s]
            t += rng.exponential(1.0 / out)
            p = G[s].copy(); p[s] = 0; p /= out
            s = rng.choice(len(lv), p=p)
    elif kind == "redraw":               # redraw from atoms at Poisson times (mean spacing `dwell`)
        atoms = np.asarray(form["atoms"], float)
        while t < T:
            times.append(t); levels.append(atoms[rng.integers(len(atoms))])
            t += rng.exponential(form["dwell"])
    elif kind == "semi":                 # semi-Markov: value from probs, gamma holding times
        vals = np.asarray(form["vals"], float); pr = np.asarray(form["probs"], float)
        while t < T:
            times.append(t); levels.append(vals[rng.choice(len(vals), p=pr)])
            t += rng.gamma(form["shape"], form["dwell"] / form["shape"])
    return np.array(times), np.array(levels)


def stationary(G):
    n = G.shape[0]
    A = np.vstack([G.T, np.ones(n)])
    b = np.zeros(n + 1); b[-1] = 1
    return np.linalg.lstsq(A, b, rcond=None)[0]


def dark_draw(law, rng):
    k = law["kind"]
    if k == "exp":
        return rng.exponential(law["mean"])
    if k == "mix":
        j = rng.choice(len(law["w"]), p=law["w"])
        return rng.exponential(law["means"][j])
    if k == "lognorm":
        return min(np.exp(rng.normal(np.log(law["median"]), law["sigma"])), law["cap"])
    if k == "gamma":
        return rng.gamma(law["shape"], law["mean"] / law["shape"])
    raise ValueError(k)


def molecule(p, rng, T):
    burn = 1000.0
    zt, zl = z_process(p["z"], rng, T, burn)
    # conformation: 0 = H, 1 = L; start from H w.p. 0.5 at -burn (burn-in makes it stationary)
    c = int(rng.random() < 0.5)
    t = -burn
    ct, cs = [t], [c]
    zi = 0
    while t < T:
        z = zl[zi]
        rate = p["kHL"] if c == 0 else p["kLH"] * z
        nxt_z = zt[zi + 1] if zi + 1 < len(zt) else np.inf
        dt = rng.exponential(1.0 / rate)
        if t + dt < nxt_z:
            t += dt; c = 1 - c
            ct.append(t); cs.append(c)
        else:
            t = nxt_z; zi += 1
    # acceptor: alternating renewal, bright exp(mean B), dark from law; start bright at -burn
    at, as_ = [], []
    t = -burn; a = 0
    while t < T:
        at.append(t); as_.append(a)
        t += rng.exponential(p["bright"]) if a == 0 else dark_draw(p["dark"], rng)
        a = 1 - a
    ct, cs, at, as_ = map(np.asarray, (ct, cs, at, as_))
    lam = rng.uniform(*p["lam"])
    n = rng.poisson(lam * T)
    tp = np.sort(rng.uniform(0, T, n))
    ticks = np.floor(tp / TICK).astype(np.int64)
    tq = ticks * TICK
    cc = cs[np.searchsorted(ct, tq, side="right") - 1]
    aa = as_[np.searchsorted(at, tq, side="right") - 1]
    eps = np.where(aa == 1, p["epsD"], np.where(cc == 0, p["epsH"], p["epsL"]))
    col = (rng.random(n) < eps).astype(np.int8)
    return ticks, col, int(np.floor(T / TICK))


def dataset(p, seed):
    rng = np.random.default_rng(seed)
    mols = []
    for m in range(p["n_mol"]):
        T = min(100.0 + rng.exponential(p["T_mean"]), 2000.0)
        mols.append(molecule(p, rng, T))
    return mols
