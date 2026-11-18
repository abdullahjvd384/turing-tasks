"""Complete-information wall: with the TRUE decision partition, parents AND cuts (re-simulated with the hidden
specifications' seeds by tests/generate_data.py's simulator), is the scored truth identified, and how far off are the
liveness shortcuts even with perfect labels?

For each hidden specification: the delay laws (c_j, gamma_j) are fitted by maximum likelihood from the true parent
lags with each parent's exposure G_j(e - t) up to the end of its liveness (or of the record); B = reactions /
exposure; A = (I + M) B with the generating burst composition M. The same with the exposures of three shortcuts:
'exact reading' (the true partition read without errors, eps = delta = 0: a trade ends at the first later trade of a
different decision on its instrument; the perfect-recognition control), 'linear' (every trade live for its whole
support) and 'lastprint' (every later trade on the instrument is a cut).
Printed: worst |A error|, signed spectral-radius error and worst |abandoned-share error| (the shortcut's own share).

usage: python complete_information.py
"""
import importlib.util
import os

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gen", os.path.join(HERE, "..", "..", "tests", "generate_data.py"))
G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
D, LAT, CUT = G.D, G.LAT, G.CUT


def logg(s, c, g):
    x = np.clip(s - LAT, 0, CUT)
    z = 1 - (1 + CUT / c) ** (-g)
    return np.log(g / c) - (1 + g) * np.log1p(x / c) - np.log(z)


def fit_and_score(sp, t, inst, par, end_live, T):
    ch = par >= 0
    N = np.zeros((D, D)); np.add.at(N, (inst[ch], inst[par[ch]]), 1)
    Bh = np.zeros((D, D)); cs, gs = [], []
    for j in range(D):
        sel = ch.copy(); sel[ch] = inst[par[ch]] == j
        lags = t[sel] - t[par[sel]]
        s = inst == j
        expo_t = np.minimum(end_live[s], T) - t[s]
        f = lambda x: -(logg(lags, np.exp(x[0]), np.exp(x[1])).sum()
                        - lags.size * np.log(G.lomax_cdf(expo_t, np.exp(x[0]), np.exp(x[1])).sum()))
        best = min((minimize(f, np.log([c0, g0]), method="L-BFGS-B",
                             bounds=[(np.log(2), np.log(20)), (np.log(.4), np.log(.9))])
                    for c0 in (3, 8, 15) for g0 in (.45, .65, .85)), key=lambda r: r.fun)
        c, g = np.exp(best.x); cs.append(c); gs.append(g)
        Bh[:, j] = N[:, j] / G.lomax_cdf(expo_t, c, g).sum()
    M = G.legs_mean(sp["burst"]) * np.asarray(sp["burst"]["mix"], float).T
    A = (np.eye(D) + M) @ Bh
    q = np.array([np.mean(1 - G.lomax_cdf(end_live[inst == j] - t[inst == j], cs[j], gs[j])) for j in range(D)])
    return A, q


print(__doc__.split("usage")[0].strip()); print()
print("file      | true partition and cuts: A err / rho err / q err | exact reading: A / rho / q | linear | lastprint")
worst = np.zeros(3)
for h in range(1, 7):
    sp = G.SPECS[f"hidden/dataset_{h}"]
    sim = G.simulate(sp, np.random.default_rng(sp["seed"]))
    t, inst, par, sup = sim["t"], sim["inst"], sim["parent"], sim["sup"]
    T = sp["days"] * G.DAY
    rec = G.truth_record(sp, sim)
    At = np.asarray(rec["branching_matrix"]); qt = np.asarray(rec["abandoned_share"]); rt = rec["spectral_radius"]
    nxt = np.full(t.size, np.inf); exact = np.full(t.size, np.inf)
    dec = sim["dec"]
    for j in range(D):
        idx = np.flatnonzero(inst == j); nxt[idx[:-1]] = t[idx[1:]]
        cut = np.inf                                        # exact reading: next trade of another decision
        for a in range(idx.size - 1, -1, -1):
            exact[idx[a]] = cut
            if a > 0 and dec[idx[a]] != dec[idx[a - 1]]:
                cut = t[idx[a]]
    cells = []
    for name, end_live in (("true", sup + LAT), ("exact", exact + LAT), ("linear", np.full(t.size, np.inf)),
                           ("lastprint", nxt + LAT)):
        A, q = fit_and_score(sp, t, inst, par, end_live, T)
        e = (np.abs(A - At).max(), max(abs(np.linalg.eigvals(A))) - rt, np.abs(q - qt).max())
        if name == "true":
            worst = np.maximum(worst, [e[0], abs(e[1]), e[2]])
        cells.append(f"{e[0]:.3f} / {e[1]:+.3f} / {e[2]:.3f}")
    print(f"hidden_{h}  | " + " | ".join(cells), flush=True)
print(f"\nworst with the true partition: A {worst[0]:.3f}, |rho| {worst[1]:.3f}, q {worst[2]:.3f}")
