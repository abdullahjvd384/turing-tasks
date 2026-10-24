"""Exact sampling of the two-path model on a fine graph (dense expm per force), plus noise."""
import sys, math, numpy as np
from scipy.linalg import expm
sys.path.insert(0, "../../../tasks/task-393490/tests")
import generate_data as GD
import graph as Gr


def simulate(G0, G1, G2, logD, xl, xr, forces, dts, nobs, sigma, seed, lo=-12.0, hi=40.0, h=0.0325):
    rng = np.random.default_rng(seed)
    xs, lab, ei, ej, xe, h = Gr.build_graph(lo, hi, h, xl, xr)
    out = []
    for f, dt, n in zip(forces, dts, nobs):
        U = Gr.potentials(xs, lab, G0, G1, G2, f)
        Q = Gr.generator_sparse(U, ei, ej, xe, logD, h).toarray()
        P = np.clip(expm(Q * dt), 0.0, None)
        cum = np.cumsum(P / P.sum(1, keepdims=True), 1); cum[:, -1] = 1.0
        pi = np.exp(-(U - U.min())); pi /= pi.sum()
        s0 = min(int(np.searchsorted(np.cumsum(pi), rng.random())), len(xs) - 1)
        idx = GD._walk(cum, s0, rng.random(n))
        x = xs[idx] + (rng.random(n) - 0.5) * h
        out.append(np.round(x + sigma * rng.standard_normal(n), 4))
    return out
